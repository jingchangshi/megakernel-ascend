#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Standalone GLM5.2 benchmark: task comparison (120/0/0) and three 50/50/8 runs.

The AscendC and TD configurations use their selected RMSNorm providers.
Golden provides the pipeline reference.
The five workloads are resumable by source/runtime identity. Copy this Python file
anywhere and select the checkout with --repo-root.
"""
from __future__ import annotations

import argparse
import copy
from collections import defaultdict
import csv
import ctypes
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
from functools import wraps
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import ssl
import struct
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from unittest.mock import patch

ROOT = Path(os.environ.get("GLM52_PROFILE_REPO_ROOT", Path.cwd())).resolve()
for _candidate in Path(__file__).resolve().parents:
    if (_candidate / "python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py").is_file():
        ROOT = _candidate
        break
PIPELINE = ROOT / "python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py"
VARIANTS = ("ascendc", "td")
ISSUE_WORKLOADS = ("profile-ascendc", "profile-td", "pipeline-golden",
                   "pipeline-ascendc", "pipeline-td")
CAPACITY = 10000
METRICS_BYTES = 64 + CAPACITY * 64

# Public names used by the GLM5.2 runtime adapter.  Keep the native trace name
# in ``operator_raw_names`` so the report remains auditable after normalization.
DISPLAY_OPERATOR_NAMES = {
    "arg_max_v2": "argmax_v2",
    "concat_d": "concat_D",
    "equal_scalar_1d": "equal",
    "index_rows": "index",
    "moe_init_routing_v3": "moe_init_routing",
    "router_projection": "matmul_f32_bf16 (router_proj)",
}


def display_operator_name(name):
    return DISPLAY_OPERATOR_NAMES.get(name, name)


def report_versions(source):
    """Expose only the three source versions; cache identities stay in JSON."""
    identity = source.get("identity", {})
    golden = identity.get("ascendc_commit") or (source.get("golden_runtime") or {}).get("commit")
    td = identity.get("td_commit") or source.get("revision")
    script = identity.get("script_sha256") or source.get("script_sha256")
    return [f"- Golden commit: `{golden or 'unknown'}`",
            f"- TD commit: `{td or 'unknown'}`",
            f"- Script version (SHA256): `{script or 'unknown'}`", "",
            "Golden commit 标识参考 Megakernel/BlockRT 源码，TD commit 标识被测 TD 源码。"
            "Script version 校验采集时运行的 glm52_benchmark.py 文件内容。离线分析沿用采集版本，"
            "旧数据缺少的版本显示为 `unknown`。", ""]


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def report_timing(suite):
    def display(name):
        value = suite.get(name)
        if not value:
            return "未记录"
        return datetime.fromisoformat(value).astimezone(
            timezone(timedelta(hours=8))).isoformat(sep=" ", timespec="seconds")

    return [f"- 启动时间：`{display('started_at')}`",
            f"- 结束时间：`{display('finished_at')}`", ""]


def operator_table_notes():
    return ["", "**算子表逐列说明与统计边界**", "",
            "- **Operator** 用归一化后的 runtime adapter 名称标识算子。"
            "一次 adapter 调用可以注册多个 native op_id。",
            "- **AscendC span (us/op)** 先在每个 rank、每个 adapter 调用实例内计算"
            " max(task end) − min(task begin)，再将所有 rank 的实例 span 累加并除以这些实例的总数，"
            "单位微秒/调用。首尾区间包含 task 之间的调度间隙。"
            "callback 完全跳过的调用计数仍保留，span 记零。",
            "- **AscendC op calls** 统计该类 adapter 调用实例在所有参与 rank 上的总数。"
            "最终报告按实际物理卡数汇总调用实例，不是单卡调用数。"
            "AscendC 与 TD 的 op calls 相同，因此主表不重复增加 TD op calls 列。",
            "- **AscendC span total (ms)** 等于 AscendC span (us/op) × AscendC op calls ÷ 1000。"
            "在同一设备的时钟域内计算每次调用的时长，再把各 rank 的结果累加。并行调用分别计入。",
            "- **AscendC span share** 等于该行 AscendC span total ÷ 所有算子行的 AscendC span total 之和 × 100%。"
            "按此列降序排列，未四舍五入的有效占比合计为 100%。",
            "- **TD span (us/op)** 在 TD 配置下使用同一调用实例 span 公式及跨 rank 汇总方式，单位微秒/调用。",
            "- **TD span total (ms)** 等于 TD span (us/op) × TD op calls ÷ 1000，累计所有参与 rank 的调用 span。",
            "- **TD span share** 等于该行 TD span total ÷ 所有算子行的 TD span total 之和 × 100%。"
            "其分母独立于 AscendC，未四舍五入的有效占比合计为 100%。",
            "- **TD/AscendC** 等于 TD span (us/op) ÷ AscendC span (us/op)，大于 1 表示 TD 更慢。"
            "当前脚本仅在 profile 阶段执行成功、调用数匹配且该组精度比较通过时输出倍数。"
            "精度失败时仍显示实测时间。",
            "- **AscendC task work (us/op)** 累加 AscendC 配置的逻辑 task 时长，"
            "再除以所有 rank 的该类 adapter 调用实例总数，单位微秒/调用。",
            "- **TD task work (us/op)** 在 TD 配置下使用同一 task work 公式。"
            "并行 task 分别计时并累计，因此 task work 可能大于 op span。计算气泡应查看逐 worker 的空闲区间。"
            "task 区间也可能包含等待和插装开销。",
            "- **Tasks A/TD** 依次列出 AscendC、TD 配置在所有 rank、所有调用实例中实际执行的逻辑 task 总数。"
            "同一 rank/replay 的 (op_id, tile_id) 算一个逻辑 task；MIX 的 cube/vector 多条记录合并为"
            "最早开始到最晚结束，并计为一个 task。", "",
            "本表测量开启 AICore 插装的 120/0/0 prefill，两边均在 TD 框架内运行。"
            "这里的 op 指 adapter 调用实例，task/tile 指 native op 的"
            "逻辑调度单元，worker 指实际执行 lane。不同 tiling 的 task 数可以不同。"
            "op span 描述单次调用的首尾窗口，调用窗口之间可能重叠。"
            "后面的端到端表测量关闭插装的 50/50/8 模型 API 调用。", ""]


def tile_table_notes():
    return ["", "**Tile/task 差异表逐列说明**", "",
            "- **Operator** 沿用算子主表的 adapter 显示名。",
            "- **AscendC tasks** 统计 AscendC 配置在所有 rank 的实测逻辑 task 总数。",
            "- **TD tasks** 在 TD 配置下按相同规则计数。",
            "- **TD - AscendC** 等于 TD tasks 减去 AscendC tasks，正值表示 TD 实际执行的 task 更多，单位为个。",
            "- **Raw operator name** 保留转换显示名前的 adapter 语义标签。原始 capture labels 另用 `task_type` 记录 native task 类型。", "",
            "本表按实测逻辑 task 总数之差筛选。tiling、native 节点数和 callback 跳过都可能改变计数。"
            "布局差异可查逐调用的 tile 明细，调用数差异可查 `count_match`，精度结果见精度表。", ""]


def pipeline_table_notes(*, accuracy_column=False):
    notes = ["", "**端到端表逐列说明与计时边界**", "",
             "- **Provider** 标明执行配置。Golden 走参考 BlockRT 模型，ascendc 走 TD 框架的 AscendC 算子配置"
             "td 走 TD 框架的 TD 算子配置。",
             "- **Prefill ms** 测量预热后的一次 50-token target prefill，单位毫秒。冷启动 TTFT 的统计口径还会涉及准备与启动开销。",
             "- **Cached TPOT ms** 取 50 次 target decode 中、所有 rank 都标记 `cache_reused` 的样本均值，"
             "单位毫秒/次。缓存指此轮已观察到复用同一图。没有命中样本时显示 `n/a`。"
             "KV prefix cache 衡量输入前缀复用，服务侧 token 延迟还会受到请求调度影响。",
             "- **Decode mean ms** 是全部 50 次 target decode forward 的单次均值，含图缓存未命中的步。"
             "MTP 另列计时。若需计算 50 次 target decode 的累计值，可用这个均值乘 50。",
             "- **MTP phase ms** 是 51 次 phase API 调用的均值，覆盖 1 次 prefill phase 和 50 次 decode phase。"
             "每个样本测量一次单阶段前向。",
             "- **MTP sequence ms** 是 51 次 sequence API 调用的均值。每个样本测量一整次 8 步 draft。"
             "投机接受率和服务吞吐需要另行测量。"]
    if accuracy_column:
        notes += ["- **Accuracy** 显示本行对 Golden 的输出比较结果。Golden 行标记为 `reference`。"]
    notes += ["- **Exit** 记录 workload 阶段状态码，0 表示执行阶段成功。缺失完整计时记录会被校验为阶段失败。"
              "数值精度由精度表记录。", "",
              "对相同 `(step, phase)` 先取最慢 rank 的耗时，再对筛选后的调用取均值。50/50/8 每 rank"
              "应有 153 次计时调用（1 + 50 + 51 + 51）。计时区间包围模型 API 调用，权重加载、预编译和"
              "调用外的 trace 读写发生在区间之外。缺少 NPU Event 接口时，pipeline 回退到带同步的 host 计时。",
              "括号倍数等于本行指标 ÷ Golden 同列指标。Golden 的基准倍数为 1.00×，大于 1 表示更慢。"
              "当前脚本仅对记录完整、阶段成功且对 Golden 精度通过的候选行输出倍数；"
              "`diagnostic` 表示有原始时间且未给出有效倍数，可能由精度失败触发。"
              "`n/a` 表示缺少该指标的样本，或比值无有效分母。", ""]
    return notes


def accuracy_table_notes(accuracy, *, max_error=False):
    notes = ["", "**精度表逐列说明**", "",
             "- **Comparison / Accuracy comparison** 按 `候选-vs-参考` 命名。profile 比较 120/0/0 的两套 TD 配置，"
             "pipeline 比较 50/50/8 的配置配对。",
             "- **Result** 在所有 rank 的必检输出均通过时标记 PASS。数值不符、文件缺失或比较失败都可标记 FAIL。",
             "- **Failed / checked tensors** 显示跨 rank 的失败数和已检查记录数。一个张量可包含多个 token。"
             "若 rank 缺少必需文件，错误会计为一次失败，即使该 rank 没有可检查的张量。",
             "- **Mismatched elements** 累加逐张量比较中报告的超容差或非有限元素。不同 rank 的张量可能包含"
             "相同的模型输出。某项比较也可能因文件缺失或 dtype 不符失败，此时该列可以为 0。"]
    if max_error:
        notes += ["- **Max abs error** 取该配对已计算出的 `|候选值 − 参考值|` 的最大值，单位随张量数值而定。"
                  "缺少可用误差数据时显示 `n/a`。"]
    notes += ["", f"比较使用 `atol={accuracy.get('atol', 'unknown')}` 和 `rtol={accuracy.get('rtol', 'unknown')}`。"
              "浮点按 `|actual − reference| ≤ atol + rtol × |reference|` 判断，整数逐元素比较，dtype 也须一致。"
              "Overall 在所有配对通过时显示 PASS。执行状态可查端到端表中的 Exit。", ""]
    return notes


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _canonical_hash(value):
    """Return a stable identity for a benchmark input or completed stage."""
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _git_revision(path, label, explicit=None):
    """Resolve a source revision used to decide whether a stage can be reused."""
    if explicit:
        return str(explicit)
    result = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                            text=True, capture_output=True)
    revision = result.stdout.strip()
    if result.returncode or not revision:
        raise RuntimeError(f"cannot resolve {label} commit under {path}; pass the explicit commit option")
    return revision


def _git_parent_revision(path, label):
    """Resolve the source revision measured by a benchmark commit."""
    result = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD^"],
                            text=True, capture_output=True)
    revision = result.stdout.strip()
    if result.returncode or not revision:
        raise RuntimeError(
            f"cannot resolve parent {label} commit under {path}; pass --td-commit explicitly")
    return revision


def _stage_hash(identity, job):
    return _canonical_hash(dict(identity=identity, stage=job))


def configure_root(value):
    """Resolve the repository explicitly so this file can live outside it."""
    global ROOT, PIPELINE
    if value is not None:
        ROOT = Path(value).resolve()
    PIPELINE = ROOT / "python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py"
    if not PIPELINE.is_file():
        raise FileNotFoundError(f"pipeline not found under --repo-root: {PIPELINE}")


def pipeline():
    sys.path.insert(0, str(ROOT / "python"))
    sys.path.insert(0, str(PIPELINE.parent))
    spec = importlib.util.spec_from_file_location("prefill_profile_pipeline", PIPELINE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def options(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, add_help=False)
    parser.add_argument("--profile-root", "--output", type=Path,
                        help="output directory for the resumable benchmark run")
    parser.add_argument("--outperf", type=Path,
                        help="directory receiving the combined operator and pipeline report.md")
    parser.add_argument("--repo-root", type=Path, default=None,
                        help="TD repository root; required when this script is copied outside the repository")
    parser.add_argument("--analyze-only", type=Path, help="regenerate reports from a saved run without an NPU")
    parser.add_argument("--compile-cache-dir", type=Path,
                        help="persistent Triton compiler cache directory for TD workers")
    parser.add_argument("--golden-cache-dir", type=Path,
                        help="reuse a validated pipeline-golden directory and skip the Golden worker")
    parser.add_argument("--ticks-per-us", type=float, default=1000.0, help="A5 counter frequency")
    parser.add_argument("--td-commit", help="TD source commit used in the resumable identity (default: parent of HEAD)")
    parser.add_argument("--ascendc-commit", help="AscendC runtime commit used in the resumable identity")
    parser.add_argument("--accuracy-mode", choices=("summary", "full"), default="summary",
                        help="accuracy comparison mode; summary is chunked and is the default")
    parser.add_argument("--accuracy-cpu-threads", type=int, default=1,
                        help="CPU threads in the isolated accuracy/report process (default: 1)")
    parser.add_argument("--analysis-timeout", type=float, default=1800.0,
                        help="maximum seconds for post-worker accuracy/statistics analysis")
    parser.add_argument("--analysis-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--create-issue", action="store_true",
                        help="after a complete run, publish report.md as a GitCode issue")
    parser.add_argument("--gitcode-repo", default="Timi3/ascend-profiling-info",
                        help="GitCode owner/repository for --create-issue")
    parser.add_argument("--variant", choices=VARIANTS, help=argparse.SUPPRESS)
    parser.add_argument("--suite-worker", choices=("provider", "golden"), help=argparse.SUPPRESS)
    parser.add_argument("--workload", choices=("profile", "pipeline"), help=argparse.SUPPRESS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--operator-only", action="store_true", help="run only the two 120/0/0 workloads")
    mode.add_argument("--pipeline-only", action="store_true", help="run only the three 50/50/8 workloads")
    if "--help" in argv or "-h" in argv:
        parser.print_help()
        print("\nInput/device options (suite workloads fixed to 120/0/0 and 50/50/8):")
    opt, forwarded = parser.parse_known_args(argv)
    if not math.isfinite(opt.analysis_timeout) or opt.analysis_timeout <= 0:
        parser.error("--analysis-timeout must be finite and positive")
    if opt.accuracy_cpu_threads < 1:
        parser.error("--accuracy-cpu-threads must be positive")
    return opt, forwarded


def install_routes(variant, *, label_tasks=True, changes=None):
    """Keep semantic call labels separate from task IDs and generated code."""
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import runtime, runtime_adapters
    provider = runtime_adapters.RuntimeProviderBuilder
    operators = tuple(runtime_adapters.ASCENDC_DEBUG_BACKENDS)

    def expected(op):
        return variant

    routes = {name: expected(name) for name in operators}
    if not label_tasks:
        return routes

    def decorate(name, method):
        @wraps(method)
        def call(self, *args, **kwargs):
            outer = getattr(self, "_perf_call", None)
            if outer is not None:
                return method(self, *args, **kwargs)
            expected_provider = expected(name)
            actual = self.provider(name)
            if actual != expected_provider or self.provider_policy[name] != expected_provider:
                raise RuntimeError(f"{name}: expected {expected_provider}, got {actual}; no auto fallback allowed")
            invocation = getattr(self, "_perf_invocations", 0)
            self._perf_invocations = invocation + 1
            self._perf_call = dict(operator=name, invocation=invocation, provider=actual)
            try:
                return method(self, *args, **kwargs)
            finally:
                self._perf_call = None
        return call

    for name in operators:
        method = getattr(provider, "make_" + name)
        replacement = decorate(name, method)
        if changes is None:
            setattr(provider, "make_" + name, replacement)
        else:
            changes.enter_context(patch.object(provider, "make_" + name, replacement))

    original_register = runtime.RuntimeModelBuilder._register_op

    def register(self, op_type, io_tensors, **kwargs):
        label = getattr(self, "_perf_call", None)
        if label is None:
            raise RuntimeError(f"unlabelled model task {op_type}; refusing an incomplete operator report")
        # Verify the selected implementation really registered the expected route.
        ascendc = op_type.startswith("ascendc_") or op_type.startswith("planned_ascendc_")
        if ascendc != (label["provider"] == "ascendc"):
            raise RuntimeError(f"{label['operator']}: unexpected {op_type} task in {variant} run")
        op_id = original_register(self, op_type, io_tensors, **kwargs)
        if not hasattr(self, "_perf_labels"):
            self._perf_labels = {}
        self._perf_labels[op_id] = dict(label, task_type=op_type)
        return op_id

    if changes is None:
        runtime.RuntimeModelBuilder._register_op = register
    else:
        changes.enter_context(patch.object(runtime.RuntimeModelBuilder, "_register_op", register))
    return routes


class Capture:
    """Read the completed TD Metrics before another replay overwrites them."""

    def __init__(self, directory, variant, rank, ticks):
        self.directory, self.variant, self.rank, self.ticks = directory, variant, rank, ticks
        directory.mkdir(parents=True, exist_ok=False)
        self.measured = False
        self.builder = None
        self.launches = 0
        self.acl = ctypes.CDLL("libascendcl.so")
        self.acl.aclrtMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.acl.aclrtMemcpy.restype = ctypes.c_int

    def copy(self, address, size):
        buffer = ctypes.create_string_buffer(size)
        status = self.acl.aclrtMemcpy(buffer, size, ctypes.c_void_p(address), size, 2)
        if status:
            raise RuntimeError(f"Metrics D2H failed: status={status} size={size}")
        return buffer.raw

    def save(self, metadata, runtime):
        address = runtime["aic_context"]
        if not address or self.builder is None:
            raise RuntimeError("missing native context or model builder")
        context = self.copy(address, 48)
        metrics = struct.unpack_from("<Q", context, 8)[0]
        flags, level = struct.unpack_from("<Ii", context, 16)
        ops, blocks, cubes, vectors, device = struct.unpack_from("<5H", context, 32)
        if (not metrics or not flags & 2 or level != 0 or not 0 < ops < 32768
                or not 0 < blocks <= cubes or not 0 < cubes + vectors <= 128):
            raise RuntimeError("unsupported AicCtx ABI or profiling configuration")
        if metadata.get("platform") != "A5" or metadata.get("device_id") != device:
            raise RuntimeError("this collector supports the A5 Metrics layout only")
        if (runtime["device_id"], runtime["op_len"], runtime["block_dim"]) != (device, ops, blocks):
            raise RuntimeError("Session report differs from the profiled device context")
        labels = {key: dict(value) for key, value in self.builder._perf_labels.items()}
        tasks = self.builder._op_table
        if set(labels) != set(range(ops)) or len(metadata["ops"]) != ops:
            raise RuntimeError("graph/task IDs changed (fusion/reordering/ABI)")
        for op in metadata["ops"]:
            task = tasks[op["id"]]
            if op["type"] != task.extra_params["opgraph_op_name"]:
                raise RuntimeError("native operator order differs from capture labels")
            labels[op["id"]]["tile_count"] = self.builder.tiling_table()[op["id"]].tilecnt
        rows, counts = [], []
        for worker in range(cubes + vectors):
            base = metrics + worker * METRICS_BYTES
            count, complete = struct.unpack("<qq", self.copy(base, 16))
            if not 0 <= count < CAPACITY or complete != 1:
                raise RuntimeError(f"incomplete/saturated Metrics: worker={worker} count={count}")
            counts.append(count)
            payload = self.copy(base + 64, count * 64) if count else b""
            for index in range(count):
                op, tile, _, begin, end = struct.unpack_from("<hhiqq", payload, index * 64)
                if (op not in labels or not 0 <= tile < labels[op]["tile_count"]
                        or begin <= 0 or end < begin):
                    raise RuntimeError("invalid TaskStat; refusing misleading performance numbers")
                rows.append([worker, op, tile, begin, end])
        if not rows:
            raise RuntimeError("no task timestamps")
        self.launches += 1
        if self.launches != 1:
            raise RuntimeError("expected one measured prefill replay per rank")
        write_json(self.directory / "prefill.json", dict(
            schema_version=1, variant=self.variant, rank=self.rank, tokens=120,
            decode_steps=0, mtp_steps=0, phase="prefill", ticks_per_us=self.ticks,
            source="TD Session.runtime_report().aic_context / native Metrics",
            profile_flags=flags, profile_level=level, metadata=metadata,
            labels=labels, worker_counts=counts,
            row_format=["worker", "op", "tile", "begin_tick", "end_tick"], rows=rows))
        print(f"[PREFILL_OP_CAPTURE] variant={self.variant} rank={self.rank} tasks={len(rows)}", flush=True)

    def install(self, module, changes):
        from triton_dist.mega_kernel_ascend.models_blade import profile_metadata
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import RuntimeModelBuilder
        original_run = RuntimeModelBuilder.run_pipeline
        original_timed = module._device_timed_call
        original_write = profile_metadata.write_profile_metadata

        def run(builder, *args, **kwargs):
            if builder.runtime_plan.static_fusion or builder.runtime_plan.fusion_groups:
                raise RuntimeError("static fusion is unsupported by the operator label map")
            self.builder = builder
            try:
                return original_run(builder, *args, **kwargs)
            finally:
                self.builder = None

        def write_metadata(metadata):
            # Keep ea6e276f's run_profiled_session and metadata export intact.
            # Its native profiled run has completed before this hook is called.
            path = original_write(metadata)
            if self.measured:
                if self.builder is None or self.builder._runtime_session is None:
                    raise RuntimeError("profile metadata has no active model Session")
                self.save(metadata, self.builder._runtime_session.runtime_report())
            return path

        def timed(*args, **kwargs):
            self.measured = True
            try:
                return original_timed(*args, **kwargs)
            finally:
                self.measured = False

        changes.enter_context(patch.object(RuntimeModelBuilder, "run_pipeline", run))
        changes.enter_context(patch.object(profile_metadata, "write_profile_metadata", write_metadata))
        changes.enter_context(patch.object(module, "_device_timed_call", timed))


def launch_summary(document):
    if (document.get("schema_version") != 1 or document.get("phase") != "prefill"
            or (document.get("tokens"), document.get("decode_steps"), document.get("mtp_steps")) != (120, 0, 0)):
        raise ValueError("capture is not a 120/0/0 prefill")
    tick = document["ticks_per_us"]
    if not math.isfinite(tick) or tick <= 0:
        raise ValueError("invalid tick frequency")
    labels = {int(key): value for key, value in document["labels"].items()}
    if any(label["provider"] != document["variant"]
           for label in labels.values()):
        raise ValueError("mixed providers in an all-provider capture")
    rows = document["rows"]
    if not rows:
        raise ValueError("empty capture")
    by_invocation = {}
    for label in labels.values():
        key = (label["operator"], label["invocation"])
        by_invocation.setdefault(key, [])
    for row in rows:
        label = labels[row[1]]
        if row[4] < row[3]:
            raise ValueError("negative task interval")
        by_invocation[(label["operator"], label["invocation"])].append(row)
    envelope = (max(r[4] for r in rows) - min(r[3] for r in rows)) / tick
    if envelope <= 0:
        raise ValueError("empty network envelope")
    instances, logical_tasks = [], []
    for (name, invocation), tasks in by_invocation.items():
        span = (max(r[4] for r in tasks) - min(r[3] for r in tasks)) / tick if tasks else 0.0
        by_task = defaultdict(list)
        for row in tasks:
            by_task[(row[1], row[2])].append(row)
        task_durations = []
        for (op_id, tile_id), records in by_task.items():
            # One MIX task can have cube/vector records. Count the logical
            # task once, measuring from its first worker start to its last end.
            begin = min(row[3] for row in records)
            end = max(row[4] for row in records)
            duration = (end - begin) / tick
            task_durations.append(duration)
            logical_tasks.append(dict(operator=name, invocation=invocation, op_id=op_id,
                tile_id=tile_id, duration_us=duration, worker_records=len(records),
                begin_tick=begin, end_tick=end))
        instances.append(dict(operator=name, invocation=invocation, span_us=span,
                              task_count=len(by_task), task_duration_sum_us=sum(task_durations),
                              worker_records=len(tasks), skipped=not tasks))
    return dict(network_span_us=envelope, instances=instances, tasks=logical_tasks)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(root, *, accuracy=None):
    root = Path(root).resolve()
    run = json.loads((root / "run.json").read_text(encoding="utf-8"))
    summaries, groups = {}, {variant: defaultdict(list) for variant in VARIANTS}
    for variant in VARIANTS:
        summaries[variant] = []
        for rank in range(run["tp_size"]):
            path = root / variant / "metrics" / f"rank_{rank}" / "prefill.json"
            document = json.loads(path.read_text(encoding="utf-8"))
            if document["rank"] != rank or document["variant"] != variant:
                raise ValueError(f"wrong capture identity in {path}")
            summary = launch_summary(document)
            summaries[variant].append(dict(rank=rank, **summary))
            for item in summary["instances"]:
                groups[variant][item["operator"]].append(dict(rank=rank, **item))
    rows = []
    for name in sorted(set(groups["ascendc"]) | set(groups["td"])):
        row = {"operator": name}
        for variant in VARIANTS:
            instances = groups[variant].get(name, [])
            total = sum(item["span_us"] for item in instances)
            task_count = sum(item["task_count"] for item in instances)
            task_duration = sum(item["task_duration_sum_us"] for item in instances)
            network = sum(item["network_span_us"] for item in summaries[variant])
            row[f"{variant}_perf_us"] = task_duration / task_count if task_count else None
            row[f"{variant}_span_share"] = total / network if instances else None
            row[f"{variant}_task_count"] = task_count
            row[f"{variant}_task_duration_sum_us"] = task_duration
            row[f"{variant}_instances"] = len(instances)
            row[f"{variant}_op_span_per_call_us"] = total / len(instances) if instances else None
            row[f"{variant}_task_work_per_call_us"] = task_duration / len(instances) if instances else None
            row[f"{variant}_span_sum_us"] = total
            # Rank clocks are independent. Sum invocation envelopes locally,
            # then average rank-local totals; never subtract rank timestamps.
            rank_totals = [sum(item["span_us"] for item in instances if item["rank"] == rank)
                           for rank in range(run["tp_size"])]
            row[f"{variant}_op_total_ms"] = total / run["tp_size"] / 1000 if instances else None
            row[f"{variant}_op_total_min_ms"] = min(rank_totals) / 1000 if instances else None
            row[f"{variant}_op_total_max_ms"] = max(rank_totals) / 1000 if instances else None
            row[f"{variant}_task_total_ms"] = task_duration / run["tp_size"] / 1000 if instances else None
            row[f"{variant}_skipped_instances"] = sum(item["skipped"] for item in instances)
        row["count_match"] = all(
            sum(item["rank"] == rank for item in groups["ascendc"].get(name, [])) ==
            sum(item["rank"] == rank for item in groups["td"].get(name, []))
            for rank in range(run["tp_size"]))
        rows.append(row)
    if not rows:
        raise ValueError("no operators to compare")
    for row in rows:
        row["operator_raw_names"] = row["operator"]
        row["operator"] = display_operator_name(row["operator"])
        for variant in VARIANTS:
            row[f"{variant}_span_total_us"] = row.get(f"{variant}_span_sum_us")
            row[f"{variant}_span_total_ms"] = (row[f"{variant}_span_total_us"] / 1000
                                               if row[f"{variant}_span_total_us"] is not None else None)
    span_totals = {variant: sum(row.get(f"{variant}_span_total_us") or 0 for row in rows)
                   for variant in VARIANTS}
    for row in rows:
        for variant in VARIANTS:
            row[f"{variant}_span_total_share"] = (
                row[f"{variant}_span_total_us"] / span_totals[variant]
                if span_totals[variant] and row[f"{variant}_span_total_us"] is not None else None)
        row["tile_count_match"] = row["ascendc_task_count"] == row["td_task_count"]
        row["tile_count_delta"] = row["td_task_count"] - row["ascendc_task_count"]
    suite_path = root.parent / "suite.json"
    provenance = dict(run)
    execution_valid = None
    if suite_path.is_file():
        suite = json.loads(suite_path.read_text(encoding="utf-8"))
        provenance.update({key: suite[key] for key in ("identity", "script_sha256", "golden_runtime")
                           if key in suite})
        stages = suite["stages"]
        execution_valid = all(stages.get(f"profile-{v}", {}).get("exit_code") == 0 for v in VARIANTS)
    accuracy_passed = accuracy["passed"] if accuracy is not None else None
    for row in rows:
        row["comparison_valid"] = bool(execution_valid and accuracy_passed and row["count_match"])
        for metric, ratio in (("op_span_per_call_us", "op_span_ratio"),
                              ("task_work_per_call_us", "task_work_ratio")):
            baseline, actual = row[f"ascendc_{metric}"], row[f"td_{metric}"]
            row[ratio] = actual / baseline if row["comparison_valid"] and baseline and actual is not None else None
    destination = root / "analysis"
    destination.mkdir(exist_ok=True)
    write_csv(destination / "operators.csv", rows)
    for variant in VARIANTS:
        write_csv(destination / f"{variant}_instances.csv", [dict(rank=item["rank"], **instance)
            for item in summaries[variant] for instance in item["instances"]])
        write_csv(destination / f"{variant}_tasks.csv", [dict(rank=item["rank"], **task)
            for item in summaries[variant] for task in item["tasks"]])
    tile_mismatches = [row for row in rows if not row["tile_count_match"]]
    report = dict(schema_version=2, provenance=provenance, ranks=summaries, operators=rows,
                  tile_count_mismatches=tile_mismatches,
                  measurement=dict(op_span_per_call_us="sum of invocation spans / operator invocation count (us/call)",
                                   task_work_per_call_us="sum of logical task durations / operator invocation count (us/call)",
                                   invocation_envelope="first executed task start to last executed task end",
                                   task_total_ms="mean across ranks of the sum of logical task durations (ms)",
                                   op_span_ratio="TD op span per call / AscendC op span per call",
                                   task_work_ratio="TD task work per call / AscendC task work per call"),
                  complete=all(row["count_match"] for row in rows), execution_valid=execution_valid,
                  accuracy_passed=accuracy_passed)
    write_json(destination / "summary.json", report)
    lines = ["# TD pipeline: AscendC vs all TD", "", *report_versions(provenance),
             "120-token prefill, 0 decode, 0 MTP; one prepared replay per rank/provider.",
             "Both configurations use the selected RMSNorm provider. Same TD dispatch instrumentation; spans include waits and profiling overhead.",
             "Op span per call = sum of invocation spans / operator invocation count (us/call). Ratio = TD / AscendC op span.",
             "Invocation counts include callback-skipped calls, which contribute zero executed task time.",
             "Task work per call = sum of logical task durations / operator invocation count (us/call); includes parallel work.",
             "Cube/vector records of the same (op_id, tile_id) form one logical task envelope.",
             "Each provider's table share is normalized by its own sum of invocation spans; it is not network wall time.", "",
             f"NPU model: {run.get('npu_model', run.get('hardware', 'unknown'))}; physical ranks/cards: {run['tp_size']}",
             "AscendC span total = AscendC span/op × AscendC op calls; rows are sorted by its share.", "",
             "| Operator | AscendC span (us/op) | AscendC op calls | AscendC span total (ms) | AscendC span share | TD span (us/op) | TD span total (ms) | TD span share | TD/AscendC | AscendC task work (us/op) | TD task work (us/op) | Tasks A/TD |",
             "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in sorted(rows, key=lambda item: -(item["ascendc_span_total_us"] or 0)):
        def number(key, percentage=False):
            value = row[key]
            return "n/a" if value is None else f"{value * 100:.2f}%" if percentage else f"{value:.3f}"
        lines.append(f"| {row['operator']} | {number('ascendc_op_span_per_call_us')} | "
                     f"{row['ascendc_instances']} | {number('ascendc_span_total_ms')} | "
                     f"{number('ascendc_span_total_share', percentage=True)} | "
                     f"{number('td_op_span_per_call_us')} | {number('td_span_total_ms')} | "
                     f"{number('td_span_total_share', percentage=True)} | {number('op_span_ratio')} | "
                     f"{number('ascendc_task_work_per_call_us')} | {number('td_task_work_per_call_us')} | "
                     f"{row['ascendc_task_count']}/{row['td_task_count']} |")
    lines += operator_table_notes()
    if tile_mismatches:
        lines += ["", "## Operators with different tile/task counts", "",
                  "Different executed counts are listed for inspection; the counts alone do not prove an error.", "",
                  "| Operator | AscendC tasks | TD tasks | TD - AscendC | Raw operator name |",
                  "| :--- | ---: | ---: | ---: | :--- |"]
        for row in sorted(tile_mismatches, key=lambda item: -(abs(item["tile_count_delta"])),):
            lines.append(f"| {row['operator']} | {row['ascendc_task_count']} | {row['td_task_count']} | "
                         f"{row['tile_count_delta']:+d} | {row['operator_raw_names']} |")
        lines += tile_table_notes()
    if not report["complete"]:
        lines += ["", "INCOMPLETE: operator invocation counts differ; inspect raw labels and per-instance CSV."]
    if report.get("execution_valid") is False:
        lines += ["", "INVALID EXECUTION: a profiled worker failed; these partial task timings are diagnostic only."]
    if accuracy_passed is not True:
        lines += ["", "ACCURACY NOT PASSED: timings are diagnostic only. See the suite's accuracy.json."]
    if accuracy is not None:
        lines += ["", f"Output accuracy: {'PASS' if accuracy_passed else 'FAIL'}, "
                  f"{accuracy['failed_tensors']}/{accuracy['checked_tensors']} tensors failed, "
                  f"{accuracy['mismatched_elements']} elements outside tolerance. "
                  "See [accuracy.json](../../accuracy.json) for per-rank details."]
    (destination / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OP_PERF_REPORT] {destination / 'report.md'}", flush=True)
    if not report["complete"]:
        raise ValueError("operator invocation counts differ; see partial report")
    return report


def output_audit(module, args, changes):
    """Keep finite checks, and flag the degenerate outputs missed by the old tool."""
    import torch
    directory = args.result_dir / f"rank_{os.environ.get('RANK', '0')}"
    original = module._save_outputs

    def save(root, key, rank, outputs, requests):
        summary, errors = {}, []
        for name, value in outputs.items():
            if not (value.is_floating_point() and name.endswith(("logits", "final_hidden"))):
                continue
            x = value.detach().cpu().float()
            finite = bool(torch.isfinite(x).all())
            nonzero = int(torch.count_nonzero(x))
            summary[name] = dict(shape=list(x.shape), finite=finite, nonzero=nonzero,
                                 numel=x.numel())
            if not finite or not nonzero:
                errors.append(name)
        write_json(directory / "output-audit.json", dict(valid=not errors, errors=errors, outputs=summary))
        original(root, key, rank, outputs, requests)
        if errors:
            raise RuntimeError(f"invalid benchmark outputs (nonfinite or all-zero): {errors}")

    changes.enter_context(patch.object(module, "_save_outputs", save))


def reuse_device_exports(changes):
    """Reuse immutable exports within one workload, leaving TA's disk cache intact."""
    from triton_dist.mega_kernel_ascend.models_blade import exports
    from triton_dist.mega_kernel_ascend.models_blade.runtime_artifacts import device_bitcode_identity

    original = exports._compile_op
    artifacts = {}
    stats = dict(requests=0, hits=0, export_seconds=0.0, lookup_seconds=0.0)

    def compile_op(definition, directory, *, target, core, flags):
        started = time.perf_counter()
        # The specialization symbol includes compute.cache_key and generated
        # wrapper source. Compiler options and inherited environment must also
        # match; a requested forced compile always bypasses this memoization.
        key = (definition.symbol, definition.source, str(target), core,
               repr(sorted(flags.items())), tuple(sorted(os.environ.items())), device_bitcode_identity())
        stats["requests"] += 1
        cached = artifacts.get(key)
        forced = os.environ.get("TRITON_ALWAYS_COMPILE", "").lower() in ("1", "true", "on")
        if cached is not None and not forced and cached.library.object_file.is_file():
            from triton.backends.ascend.device_object import file_digest
            if file_digest(cached.library.object_file) == cached.content_hash:
                stats["hits"] += 1
                stats["lookup_seconds"] += time.perf_counter() - started
                return cached
        stats["lookup_seconds"] += time.perf_counter() - started
        started = time.perf_counter()
        result = original(definition, directory, target=target, core=core, flags=flags)
        stats["export_seconds"] += time.perf_counter() - started
        artifacts[key] = result
        return result

    changes.enter_context(patch.object(exports, "_compile_op", compile_op))
    return stats


def run_stage(module, args, variant, model, *, freeze):
    """Run one workload, borrowing a provider's public runtime and weights.

    Both TD configurations read the Golden trace before timed calls.
    The model/Session implementations and pipeline helpers stay untouched.
    """
    import torch
    import torch_npu  # noqa: F401
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.model_args import ForwardBatchInfo
    started = time.perf_counter()
    rank, size = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    state = json.loads((args.case_dir / "state.json").read_text(encoding="utf-8"))
    conditions = state["conditions"]
    if size != conditions["tp_size"]:
        raise ValueError("WORLD_SIZE differs from suite request")
    checkpoint = json.loads((args.case_dir / "config.json").read_text(encoding="utf-8"))
    request = torch.load(args.case_dir / "request.pt", map_location="cpu", weights_only=True)
    device_id = args.device_id + int(os.environ.get("LOCAL_RANK", 0))
    torch.npu.set_device(device_id)
    device = f"npu:{device_id}"
    torch.npu.reset_peak_memory_stats(device)
    output = args.result_dir / f"rank_{rank}"
    output.mkdir(parents=True, exist_ok=True)
    trace = Path(os.environ["GLM52_SUITE_ROOT"]) / "pipeline-golden" / f"rank_{rank}"
    replay_trace = {}
    if conditions["decode_steps"]:
        if not (trace / "complete.json").is_file():
            raise RuntimeError("Golden pipeline did not produce a complete input trace; see worker-pipeline-golden/td.log")
        complete = json.loads((trace / "complete.json").read_text())
        if complete != dict(decode_steps=50, mtp_steps=8):
            raise ValueError("Golden input trace is incomplete")
        replay_trace = {path.name: torch.load(path, map_location="cpu", weights_only=True)
                        for path in trace.glob("*.pt")}
    performance = module._Performance("td", rank, device, output, started)
    history = module._LaunchHistory("td", rank, output)
    try:
        config = module._model_dict(model.args)
        batch = dict(input_ids=request["input_ids"], positions=request["positions"], **request["rope"])
        bridge = module._bridge()
        info, ids, positions = bridge._batch(config, batch, ForwardBatchInfo, device)
        rope = {name: value.to(device) for name, value in request["rope"].items()}
        mtp_args = mtp_info = None
        if conditions["mtp_steps"]:
            mtp_args = module._model_args("td", checkpoint, conditions["checkpoint_layers"], size, rank)
            mtp_weights = module._mtp_weights("td", mtp_args, args.mtp_model_path, device)
            model.mtp_load_weights(mtp_weights, model_args=mtp_args)
            del mtp_weights
            mtp_config = module._model_dict(mtp_args)
            mtp_config["num_hidden_layers"] = mtp_args.num_nextn_predict_layers
            mtp_info, _, _ = bridge._batch(mtp_config, batch, ForwardBatchInfo, device)
            for name in ("k_cache", "v_cache", "index_k_buffer", "index_k_scale_buffer"):
                setattr(mtp_info, name, [None] * mtp_args.num_hidden_layers + list(getattr(mtp_info, name)))
        performance.setup_s = time.perf_counter() - started
        preparation = time.perf_counter()
        with torch.no_grad():
            # The pipeline preparer deduplicates layouts. Reuse its reference
            # inputs directly instead of serializing another set of fixtures.
            prepare_conditions = conditions
            # Fixed 50/50/8 stays in the first 128-token KV block. The
            # pipeline's own key therefore sees only prefill and decode
            # shapes; scanning the other 49 identical decode layouts adds no
            # compilation coverage. Keep the full walk for any other case.
            if (len(conditions["tokens"]), conditions["decode_steps"], conditions["mtp_steps"]) == (50, 50, 8):
                prepare_conditions = dict(conditions, decode_steps=1)
            reports = module._precompile_td_dispatches(
                model, prepare_conditions, trace.parent, rank, ids, positions, info, mtp_info, rope, device)
            if freeze:
                model.freeze_dispatch()
        write_json(output / "precompile.json", reports)
        print(f"[SUITE_PREPARE] variant={variant} rank={rank} "
              f"layouts={len(reports)} seconds={time.perf_counter() - preparation:.3f}", flush=True)
        performance.precompile_s = time.perf_counter() - preparation
        target_replay, mtp_replay = module._ReplayInputs(), module._ReplayInputs()
        outputs = {}
        loop = time.perf_counter()
        for step in range(conditions["decode_steps"] + 1):
            prefix = "" if step == 0 else f"decode_{step-1}."
            if step:
                name = f"decode_{step-1}_request.pt"
                saved = replay_trace[name]
                ids, positions = (saved[key].to(device) for key in ("input_ids", "positions"))
                info = module._step_info(info, rope, positions, device)
            ids, positions, info = target_replay.prepare(ids, positions, info, stage=False)
            print(f"[FORWARD] kind=td variant={variant} rank={rank}/{size} phase={prefix or 'prefill'}", flush=True)
            with torch.no_grad():
                if step == 0:
                    model.forward(ids, positions, info=info)
                    torch.npu.synchronize()
                    print("[TD_LAUNCH_COMPLETE] phase=prefill_prepare", flush=True)
                logits, elapsed, _ = module._device_timed_call(
                    torch, lambda: model.forward(ids, positions, info=info), enabled=True)
            history.record(step, "prefill" if not step else "decode",
                           ("target", module._batch_key(ids, info)), model.last_builder)
            performance.record(elapsed, "prefill" if not step else "decode", step, history.events[-1])
            hidden = model.last_outputs["final_hidden"]
            outputs[prefix + "logits"] = logits.detach().cpu().clone()
            outputs[prefix + "final_hidden"] = hidden.detach().cpu().clone()
            if conditions["mtp_steps"]:
                name = module._mtp_names(step)[2]
                saved = replay_trace[name]
                module._run_mtp_round("td", rank, step, conditions, model, mtp_args, mtp_info,
                    saved, rope, device, bridge, output, outputs, mtp_replay, history, performance)
        expected_calls = _expected_pipeline_calls(module, conditions)
        actual_calls = {(int(call["step"]), str(call["phase"])) for call in performance.calls}
        if len(performance.calls) != len(expected_calls) or actual_calls != expected_calls:
            missing = sorted(expected_calls - actual_calls)
            extra = sorted(actual_calls - expected_calls)
            raise RuntimeError(f"incomplete performance calls: {len(performance.calls)}/{len(expected_calls)}; "
                               f"missing={missing[:8]} extra={extra[:8]}")
        performance.inference_loop_s = time.perf_counter() - loop
        history.finish(conditions)
        module._save_outputs(output, state["key"], rank, outputs, ())
        print(f"[OUTPUT_DONE] variant={variant} rank={rank} tensors={len(outputs)}", flush=True)
    finally:
        performance.save()
        history.save()
        path = output / "performance.json"
        if path.is_file():
            report = json.loads(path.read_text())
            report.update(target_weights_reused=False, host_peak_rss_scope="workload_process_lifetime")
            write_json(path, report)


def release_stage(torch, model, device):
    """Close all graph/SHMEM owners before the workload process exits."""
    before = dict(allocated=torch.npu.memory_allocated(device), reserved=torch.npu.memory_reserved(device))
    torch.npu.synchronize(device)
    model.close()
    gc.collect()
    torch.npu.empty_cache()
    after = dict(allocated=torch.npu.memory_allocated(device), reserved=torch.npu.memory_reserved(device))
    return dict(before=before, after=after, weights_retained=False)


def golden_worker(module, args):
    """Use the repository's reference worker with the same output audit."""
    with ExitStack() as changes:
        output_audit(module, args, changes)
        module._worker(args)
    rank = int(os.environ.get("RANK", 0))
    directory = args.result_dir / f"rank_{rank}"
    # _worker has finished output validation, performance/lifecycle writes
    # and resource teardown. Publish a trace only after the whole call returns.
    write_json(directory / "complete.json", dict(decode_steps=50, mtp_steps=8))
    write_json(directory / "stage-status.json", dict(exit_code=0, errors=[], instrumentation=False))
    return 0


def validate_golden_cache(path, request, tp_size):
    """Validate a previous Golden result before reusing its trace/outputs."""
    path = Path(path).resolve()
    state = json.loads((request / "state.json").read_text(encoding="utf-8"))
    expected_key = state["key"]
    required = {"manifest.json", "lifecycle.json", "semantic", "performance.json", "complete.json"}
    for rank in range(tp_size):
        directory = path / f"rank_{rank}"
        if not directory.is_dir() or not required <= {item.name for item in directory.iterdir()}:
            raise ValueError(f"Golden cache is incomplete for rank {rank}: {directory}")
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("key") != expected_key or manifest.get("rank") != rank:
            raise ValueError(f"Golden cache request/rank identity differs for rank {rank}")
        value = json.loads((directory / "complete.json").read_text(encoding="utf-8"))
        if value.get("decode_steps") != 50 or value.get("mtp_steps") != 8:
            raise ValueError(f"Golden cache rank {rank} was not produced for 50/50/8")
    return path


def provider_worker(module, args, opt):
    """One fresh process group per workload; never switch profiling on a live device."""
    import torch
    import torch_npu  # noqa: F401
    import torch.distributed as dist
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import Glm52Runtime
    from triton_dist.mega_kernel_ascend.core.registry import registry

    if opt.variant == "td" and not {0, 1, 2, 3} <= registry.get_op_mapping(
            "kv_quant_sparse_flash_attention").io_policy.workspace_output_indices:
        raise RuntimeError("the selected repository lacks the QSFA scratch workspace fix; update perf before benchmarking all TD")

    root = Path(os.environ["GLM52_SUITE_ROOT"])
    rank, size = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device_id = args.device_id + int(os.environ.get("LOCAL_RANK", 0))
    device = f"npu:{device_id}"
    torch.npu.set_device(device_id)
    state = json.loads((args.case_dir / "state.json").read_text())
    request = torch.load(args.case_dir / "request.pt", map_location="cpu", weights_only=True)
    routes = install_routes(opt.variant, label_tasks=False)
    # Only host metadata/status crosses this group. Model collectives use
    # SHMEM; an HCCL all_gather_object here would launch unrelated NPU work.
    dist.init_process_group("gloo", init_method="env://" if size > 1 else
                            f"tcp://127.0.0.1:{module._port()}", rank=rank, world_size=size)
    model, failed, cleanup_failed = None, False, False
    try:
        started = time.perf_counter()
        model = Glm52Runtime.from_checkpoint(str(args.model_path), layers=state["conditions"]["layers"],
            tp_size=size, tp_rank=rank, device=device, hardware=args.hardware,
            capacity=state["conditions"]["capacity"], rope_tables=request["rope"],
            op_backends=routes, export_root=args.result_dir / f"rank_{rank}" / "exports")
        write_json(args.result_dir / f"rank_{rank}" / "weight-load.json",
                   dict(target_loads=1, target_load_seconds=time.perf_counter() - started))
        kinds = (opt.workload,)
        for kind in kinds:
            stage_args = copy.copy(args)
            stage_args.case_dir = root / ("operator-profile" if kind == "profile" else "pipeline") / "request"
            stage_args.result_dir = (root / "operator-profile" / opt.variant if kind == "profile"
                                    else root / f"pipeline-{opt.variant}")
            stage_args.op_backends = json.dumps(routes)
            directory = stage_args.result_dir / f"rank_{rank}"
            directory.mkdir(parents=True, exist_ok=True)
            write_json(directory / "providers.json", routes)
            os.environ["ENABLE_PROFILE_AICORE"] = "ON" if kind == "profile" else "OFF"
            os.environ["TD_PROFILE_METADATA_DIR"] = str(stage_args.result_dir / "profile-metadata")
            result = dict(exit_code=0, errors=[], instrumentation=kind == "profile",
                          environment={name: os.environ[name] for name in
                              ("ENABLE_PROFILE", "ENABLE_PROFILE_AICORE", "PROFILE_FILTER_LEVEL", "GLM52_TRACE_REPLAY")})
            print(f"[SUITE_WORKLOAD_BEGIN] provider={opt.variant} kind={kind} rank={rank}", flush=True)
            export_stats = None
            try:
                with ExitStack() as changes:
                    export_stats = reuse_device_exports(changes)
                    output_audit(module, stage_args, changes)
                    capture = None
                    if kind == "profile":
                        install_routes(opt.variant, changes=changes)
                        capture = Capture(root / "operator-profile" / opt.variant / "metrics" / f"rank_{rank}",
                                          opt.variant, rank, opt.ticks_per_us)
                        capture.install(module, changes)
                    # Profile preparation remains unfrozen so the next workload
                    # can compile its OFF layout through the ordinary public API.
                    run_stage(module, stage_args, opt.variant, model, freeze=kind == "pipeline")
                    if capture is not None and capture.launches != 1:
                        raise RuntimeError("worker did not capture its measured prefill")
            except Exception as error:
                result.update(exit_code=1, errors=[f"{type(error).__name__}: {error}"])
                details = traceback.format_exc()
                (directory / "stage-error.txt").write_text(details, encoding="utf-8")
                print(f"[SUITE_WORKLOAD_ERROR] provider={opt.variant} kind={kind} rank={rank}\n"
                      f"{details}", file=sys.stderr, flush=True)
            if export_stats is not None:
                result["device_exports"] = export_stats
                write_json(directory / "device-exports.json", export_stats)
                print(f"[SUITE_EXPORT_CACHE] rank={rank} {json.dumps(export_stats)}", flush=True)
            # The exception frame and all stage-local tensor owners have now
            # left scope. Cleanup is outside call timers and restored hooks.
            try:
                result["cleanup"] = release_stage(torch, model, device)
                model = None
            except Exception:
                cleanup_failed = True
                result.update(exit_code=1, cleanup_failed=True)
                result["errors"].append(traceback.format_exc())
                write_json(directory / "stage-status.json", result)
                raise  # Never continue a provider after uncertain completion.
            write_json(directory / "stage-status.json", result)
            statuses = [None] * size
            dist.all_gather_object(statuses, result["exit_code"])
            failed |= any(statuses)
            print(f"[SUITE_WORKLOAD_DONE] provider={opt.variant} kind={kind} rank={rank} "
                  f"exit={result['exit_code']} cleanup={json.dumps(result['cleanup'])}", flush=True)
        return int(failed)
    finally:
        try:
            if model is not None and not cleanup_failed:
                write_json(args.result_dir / f"rank_{rank}" / "final-cleanup.json",
                           release_stage(torch, model, device))
        finally:
            dist.destroy_process_group()


def _compare_directories_summary(actual_dir, reference_dir, *, atol, rtol, progress=None):
    """Compare semantic tensors with bounded temporary memory.

    The regular comparator intentionally materializes full boolean/error tensors for
    diagnostics.  The benchmark's default path only needs the pass/fail contract,
    so compare in chunks and retain the same per-boundary summary fields.
    """
    import torch
    actual, reference = Path(actual_dir), Path(reference_dir)
    files = sorted((*reference.glob("*.pt"), *reference.glob("*.npy")),
                   key=lambda path: path.name)
    if not files:
        raise ValueError("reference directory must contain semantic .pt or .npy tensors")
    reports = []
    chunk = 4 * 1024 * 1024
    for path in files:
        name = path.stem
        if progress:
            progress(name)
        target = actual / f"{name}.pt"
        if not target.is_file():
            reports.append(dict(name=name, passed=False,
                                error=f"no matching boundary for reference {path.name}: {target}"))
            continue
        if path.suffix == ".npy":
            import numpy as np
            expected = torch.from_numpy(np.load(path, allow_pickle=False))
        else:
            expected = torch.load(path, map_location="cpu", weights_only=True)
        observed = torch.load(target, map_location="cpu", weights_only=True)
        row = {"name": name, "actual_shape": list(observed.shape),
               "reference_shape": list(expected.shape),
               "actual_dtype": str(observed.dtype), "reference_dtype": str(expected.dtype),
               "dtype_match": observed.dtype == expected.dtype}
        if tuple(observed.shape) != tuple(expected.shape):
            row.update(passed=False, error=f"shape {observed.shape} != reference {expected.shape}")
            reports.append(row)
            continue
        floating = expected.is_floating_point()
        # The common exact PASS needs neither a difference tensor nor assert_close's
        # second full pass. NaN/Inf must still fail, even when the tensors are equal.
        if row["dtype_match"] and torch.equal(observed, expected) and (
                not floating or all(bool(torch.isfinite(part.float()).all())
                                    for part in expected.reshape(-1).split(chunk))):
            row.update(max_abs_error=0.0, mismatched_elements=0, elements=observed.numel(),
                       nonfinite_elements=0, passed=True)
            reports.append(row)
            continue
        a, b = observed.reshape(-1), expected.reshape(-1)
        bad = 0
        maximum = 0.0
        nonfinite = 0
        for begin in range(0, a.numel(), chunk):
            aa, bb = a[begin:begin + chunk], b[begin:begin + chunk]
            if floating:
                aa, bb = aa.float(), bb.float()
                finite = torch.isfinite(aa) & torch.isfinite(bb)
                close = torch.isclose(aa, bb, atol=atol, rtol=rtol) & finite
            else:
                finite = torch.ones_like(aa, dtype=torch.bool)
                close = aa == bb
            bad += int((~close).sum())
            nonfinite += int((~finite).sum())
            if aa.numel():
                delta = (aa - bb).abs() if floating else (aa.double() - bb.double()).abs()
                if not nonfinite:
                    maximum = max(maximum, float(delta.max()))
        row.update(max_abs_error=None if nonfinite else maximum, mismatched_elements=bad,
                   elements=a.numel(), nonfinite_elements=nonfinite,
                   passed=bad == 0 and row["dtype_match"])
        if bad:
            row["error"] = f"{bad} elements outside tolerance"
        elif not row["dtype_match"]:
            row["error"] = f"dtype {observed.dtype} != reference {expected.dtype}"
        reports.append(row)
    (actual / "comparison.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    return reports


def compare_accuracy(root, manifest, module, *, atol, rtol, mode="summary", progress=None):
    """Check saved rank-local outputs outside the workers and device timers."""
    if mode == "full":
        # Load the existing standalone comparator without importing the TD/NPU
        # package. Offline analysis only needs CPU PyTorch.
        spec = importlib.util.spec_from_file_location(
            "benchmark_output_comparison", PIPELINE.with_name("compare_glm5_2_outputs.py"))
        comparator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(comparator)

    report = dict(atol=atol, rtol=rtol, mode=mode, comparisons={})
    pairs_by_kind = {
        "profile": (("td", "ascendc"),),
        "pipeline": (("ascendc", "golden"), ("td", "golden"), ("td", "ascendc")),
    }
    for kind, pairs in pairs_by_kind.items():
        if not any(name.startswith(kind + "-") for name in manifest["stages"]):
            continue
        for actual, reference in pairs:
            label = f"{kind}-{actual}-vs-{reference}"
            parents = [(root / "operator-profile" / v if kind == "profile" else root / f"pipeline-{v}")
                       for v in (actual, reference)]
            ranks = []
            for rank in range(manifest["tp_size"]):
                if progress:
                    progress(f"accuracy:{label}:rank_{rank}", force=True)
                directories = [parent / f"rank_{rank}" for parent in parents]
                try:
                    left, right = [json.loads((d / "manifest.json").read_text(encoding="utf-8")) for d in directories]
                    if left["key"] != right["key"] or any(item["rank"] != rank for item in (left, right)):
                        raise ValueError("output manifests have different request or rank identities")
                    left_names, right_names = set(left["outputs"]), set(right["outputs"])
                    expected = {"logits", "final_hidden"}
                    if kind == "pipeline":
                        expected = {prefix + name for step in range(51)
                                    for prefix, phase, _ in (module._mtp_names(step),)
                                    for name in ("logits", "final_hidden", phase + "_hidden",
                                                 "mtp_tokens", "mtp_final_hidden", "mtp_final_positions")}
                    rows = [dict(name=name, passed=False, error="missing from one or both output manifests")
                            for name in sorted((expected | left_names | right_names) - (left_names & right_names))]
                    semantic = [d / "semantic" for d in directories]
                    try:
                        if mode == "full":
                            rows += comparator.compare_directories(*semantic, atol=atol, rtol=rtol,
                                                                   verbose=False, strict_dtype=True)
                        else:
                            rows += _compare_directories_summary(*semantic, atol=atol, rtol=rtol,
                                progress=(lambda name: progress(f"accuracy:{label}:rank_{rank}:{name}"))
                                if progress else None)
                    except AssertionError:
                        rows += json.loads((semantic[0] / "comparison.json").read_text(encoding="utf-8"))
                    compared = {row["name"] for row in rows}
                    rows += [dict(name=name, passed=False, error="missing semantic tensor file")
                             for name in sorted((expected | left_names | right_names) - compared)]
                    bad = [row for row in rows if not row["passed"]]
                    ranks.append(dict(rank=rank, checked=len(rows), failed=len(bad),
                                      first_failure=bad[0]["name"] if bad else None, tensors=rows))
                except (OSError, RuntimeError, ValueError, KeyError) as error:
                    ranks.append(dict(rank=rank, checked=0, failed=1, error=str(error), tensors=[]))
            comparison = dict(workload=kind, actual=actual, reference=reference, ranks=ranks,
                              passed=all(not item["failed"] and item["checked"] for item in ranks),
                              checked_tensors=sum(item["checked"] for item in ranks),
                              failed_tensors=sum(item["failed"] for item in ranks),
                              mismatched_elements=sum(row.get("mismatched_elements", 0)
                                                      for item in ranks for row in item["tensors"]),
                              max_abs_error=max((row["max_abs_error"] for item in ranks for row in item["tensors"]
                                                 if row.get("max_abs_error") is not None), default=None))
            comparison["mode"] = mode
            report["comparisons"][label] = comparison
    report["passed"] = bool(report["comparisons"]) and all(row["passed"] for row in report["comparisons"].values())
    write_json(root / "accuracy.json", report)
    if report["comparisons"]:
        write_csv(root / "accuracy.csv", [dict(comparison=name, passed=row["passed"],
                  failed_tensors=row["failed_tensors"], checked_tensors=row["checked_tensors"],
                  mismatched_elements=row["mismatched_elements"], max_abs_error=row["max_abs_error"],
                  atol=atol, rtol=rtol) for name, row in report["comparisons"].items()])
    print(f"[SUITE_ACCURACY] passed={report['passed']} report={root / 'accuracy.json'}", flush=True)
    return report


def _analysis_progress(root, phase):
    # Atomic replacement lets the supervising process read progress while a
    # tensor comparison is writing the next update.
    path = Path(root) / "analysis-progress.json"
    pending = path.with_suffix(".tmp")
    write_json(pending, dict(phase=phase, updated_at=utc_now()))
    pending.replace(path)


def _analyze_suite(root, module, opt, *, atol, rtol):
    """CPU-only analysis shared by a finished run and --analyze-only."""
    import torch
    torch.set_num_threads(opt.accuracy_cpu_threads)
    suite = json.loads((root / "suite.json").read_text(encoding="utf-8"))
    last_update = 0.0

    def progress(phase, force=False):
        nonlocal last_update
        now = time.monotonic()
        if force or now - last_update >= 1.0:
            _analysis_progress(root, phase)
            last_update = now

    accuracy = compare_accuracy(root, suite, module, atol=atol, rtol=rtol,
                                mode=opt.accuracy_mode, progress=progress)
    suite.update(accuracy_passed=accuracy["passed"], accuracy_mode=opt.accuracy_mode,
                 accuracy_tolerances=dict(atol=atol, rtol=rtol))
    suite.pop("operator_analysis_error", None)
    if any(name.startswith("profile-") for name in suite["stages"]):
        progress("operator-statistics", force=True)
        try:
            analyze(root / "operator-profile",
                    accuracy=accuracy["comparisons"].get("profile-td-vs-ascendc"))
        except (OSError, ValueError) as error:
            print(f"[OP_PERF_FAILED] {error}", file=sys.stderr, flush=True)
            suite["operator_analysis_error"] = str(error)
    if any(name.startswith("pipeline-") for name in suite["stages"]):
        progress("pipeline-statistics", force=True)
        suite["pipeline_calls_complete"] = suite_report(root, module, accuracy)
    suite["workloads_complete"] = (
        bool(suite["stages"]) and bool(suite.get("workers"))
        and all(stage.get("exit_code") == 0 for stage in suite["stages"].values())
        and all(worker.get("exit_code") == 0 for worker in suite["workers"].values()))
    suite["complete"] = (suite["workloads_complete"] and "operator_analysis_error" not in suite
                         and suite.get("pipeline_calls_complete", True))
    state = suite["analysis"]
    state.update(status="complete", phase="report", finished_at=utc_now())
    # Offline analysis preserves the time of the original benchmark run.
    if not suite.get("finished_at"):
        suite["finished_at"] = utc_now()
    pending = root / "suite.analysis.tmp"
    write_json(pending, suite)
    pending.replace(root / "suite.json")
    progress("report", force=True)
    write_combined_report(root, opt.outperf or suite.get("outperf"))
    progress("complete", force=True)
    return int(not suite["complete"])


def _run_analysis_with_watchdog(root, suite, opt, *, atol, rtol):
    """Supervise an isolated CPU process, including report generation."""
    timeout = opt.analysis_timeout
    started = time.monotonic()
    suite.update(complete=False, accuracy_passed=None)
    suite["analysis"] = dict(status="running", phase="starting", started_at=utc_now(),
                              finished_at=None, elapsed_seconds=None)
    write_json(root / "suite.json", suite)
    _analysis_progress(root, "starting")
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--repo-root", str(ROOT),
               "--analyze-only", str(root), "--analysis-worker", "--accuracy-mode", opt.accuracy_mode,
               "--accuracy-cpu-threads", str(opt.accuracy_cpu_threads),
               "--atol", str(atol), "--rtol", str(rtol)]
    if opt.outperf:
        command += ["--outperf", str(opt.outperf.resolve())]
    process = None
    error = None
    phase = "starting"
    status = "failed"
    try:
        with (root / "analysis.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            while True:
                elapsed = time.monotonic() - started
                phase = json.loads((root / "analysis-progress.json").read_text(encoding="utf-8"))["phase"]
                print(f"[SUITE_ANALYSIS_HEARTBEAT] phase={phase} elapsed_s={elapsed:.1f}", flush=True)
                remaining = timeout - elapsed
                if remaining <= 0:
                    status = "timeout"
                    raise TimeoutError(f"benchmark analysis exceeded {timeout:.1f}s in {phase}")
                try:
                    code = process.wait(timeout=min(30.0, remaining))
                    break
                except subprocess.TimeoutExpired:
                    continue
        completed = json.loads((root / "suite.json").read_text(encoding="utf-8"))
        if code or completed.get("analysis", {}).get("status") != "complete":
            raise RuntimeError(f"analysis exit={code}; see {root / 'analysis.log'}")
        status = "complete"
    except BaseException as exception:
        error = exception
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        # Only write final status once the child has exited; it cannot race with
        # the timeout handler and overwrite failed status or publish a report.
        suite.update(json.loads((root / "suite.json").read_text(encoding="utf-8")))
        suite["analysis"].update(status=status, phase="complete" if status == "complete" else phase,
                                  finished_at=utc_now(), elapsed_seconds=time.monotonic() - started)
        if error is not None:
            suite.update(complete=False)
            suite["analysis"]["error"] = str(error)
            if not suite.get("finished_at"):
                suite["finished_at"] = utc_now()
        write_json(root / "suite.json", suite)
    if error is not None:
        print(f"[SUITE_ANALYSIS_{status.upper()}] {error}", file=sys.stderr, flush=True)
        raise error
    print(f"[SUITE_ANALYSIS_DONE] elapsed_s={suite['analysis']['elapsed_seconds']:.1f}", flush=True)
    return 0 if suite["complete"] else 1


PIPELINE_STATS = {
    "cached_tpot_ms": "decode_cached",
    "decode_mean_ms": "decode_all",
    "mtp_phase_ms": "mtp_phase",
    "mtp_sequence_ms": "mtp_sequence",
}
PIPELINE_METRICS = ("prefill_ms", *PIPELINE_STATS)


def pipeline_metric_values(report):
    """Use the same metric fields in CSV and Markdown, including saved runs."""
    return {"prefill_ms": report.get("prefill_ms"),
            **{name: report[stat].get("mean_ms") if stat in report else report.get(name)
               for name, stat in PIPELINE_STATS.items()}}


def suite_report(root, module, accuracy):
    manifest = json.loads((root / "suite.json").read_text(encoding="utf-8"))
    reports = {}
    rows = []
    for variant in ("golden", *VARIANTS):
        directory = root / f"pipeline-{variant}"
        value = module._aggregate_performance(directory, manifest["tp_size"])
        expected = {(step, phase) for step in range(51) for phase in
                    (("prefill" if not step else "decode"), module._mtp_names(step)[1], "mtp_sequence")}
        actual = {(call["step"], call["phase"]) for call in value.get("calls", [])}
        value["complete"] = value["available"] and actual == expected and len(value["calls"]) == len(expected)
        value["host_peak_rss_scope"] = "workload_process_lifetime"
        value["setup_excludes_target_weight_loading"] = variant != "golden"
        value["stage_status"] = manifest["stages"].get(f"pipeline-{variant}", {})
        comparisons = accuracy["comparisons"]
        pair = comparisons.get(f"pipeline-{variant}-vs-golden")
        # Golden's validated worker is the reference. Each TD row is eligible
        # against Golden only when its own pair passed.
        value["accuracy"] = ("reference" if variant == "golden" else
                             "pass" if pair and pair["passed"] else "fail")
        value["comparison_valid"] = (value["complete"] and value["stage_status"].get("exit_code") == 0
                                     and value["accuracy"] != "fail")
        reports[variant] = value
        rows.append(dict(provider=variant, **pipeline_metric_values(value),
            complete=value["complete"], accuracy=value["accuracy"], comparison_valid=value["comparison_valid"],
            calls_observed=len(value.get("calls", ())), calls_expected=len(expected),
            exit_code=value["stage_status"].get("exit_code")))
    golden = rows[0]
    for row in rows:
        ratios = {key: row[key] / golden[key]
                  if row["comparison_valid"] and golden["comparison_valid"] and row[key] is not None
                  and golden[key] is not None and golden[key] > 0 else None for key in PIPELINE_METRICS}
        row.update({f"{key}_vs_golden": ratio for key, ratio in ratios.items()})
        reports[row["provider"]]["ratios_vs_golden"] = ratios
    write_json(root / "pipeline-performance.json", reports)
    write_csv(root / "pipeline-performance.csv", rows)
    lines = ["# GLM5.2 benchmark suite", "", *report_versions(manifest),
             "50/50/8, instrumentation OFF. All three use the Golden request trace. "
             "AscendC and TD configurations use their selected RMSNorm providers.", ""]
    if "profile-td" in manifest["stages"]:
        lines.extend(("[120/0/0 task performance](operator-profile/analysis/report.md)", ""))
    lines += [
        "| Provider | Prefill ms | Cached TPOT ms | Decode mean ms | MTP phase ms | MTP sequence ms | Accuracy | Exit |",
        "|---|---:|---:|---:|---:|---:|---|---:|"]
    for row in rows:
        values = []
        for key in PIPELINE_METRICS:
            ratio = row[f"{key}_vs_golden"]
            value = "n/a" if row[key] is None else f"{row[key]:.3f}"
            values.append(f"{value} ({ratio:.2f}×)" if ratio is not None else
                          f"{value} (diagnostic)" if row[key] is not None else value)
        label = "Golden" if row["provider"] == "golden" else row["provider"]
        lines.append(f"| {label} | " + " | ".join(values) + f" | {row['accuracy']} | {row['exit_code']} |")
    lines += pipeline_table_notes(accuracy_column=True)
    lines += ["", "[Detailed accuracy metrics](accuracy.json)", "",
              "| Accuracy comparison | Result | Failed / checked tensors | Mismatched elements | Max abs error |",
              "|---|---|---:|---:|---:|"]
    for name, comparison in accuracy["comparisons"].items():
        maximum = comparison["max_abs_error"]
        lines.append(f"| {name} | {'PASS' if comparison['passed'] else 'FAIL'} | "
                     f"{comparison['failed_tensors']} / {comparison['checked_tensors']} | "
                     f"{comparison['mismatched_elements']} | {f'{maximum:.6g}' if maximum is not None else 'n/a'} |")
    lines += accuracy_table_notes(accuracy, max_error=True)
    (root / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return all(item["complete"] for item in reports.values())


def write_combined_report(root, outperf=None):
    """Write one portable Markdown report containing both benchmark dashboards."""
    root = Path(root).resolve()
    destination = (Path(outperf).resolve() if outperf is not None else root)
    destination.mkdir(parents=True, exist_ok=True)
    suite = json.loads((root / "suite.json").read_text(encoding="utf-8"))
    operator = None
    summary = root / "operator-profile" / "analysis" / "summary.json"
    if summary.is_file():
        operator = json.loads(summary.read_text(encoding="utf-8"))
    pipeline_path = root / "pipeline-performance.json"
    pipeline = json.loads(pipeline_path.read_text(encoding="utf-8")) if pipeline_path.is_file() else None
    lines = ["# GLM5.2 benchmark report", "", *report_timing(suite), *report_versions(suite)]
    if operator is not None:
        provenance = operator.get("provenance", {})
        lines += ["## Operator comparison", "",
                  "120-token prefill, 0 decode, 0 MTP. Each configuration uses its selected RMSNorm provider.",
                  f"NPU model: {provenance.get('npu_model', provenance.get('hardware', 'unknown'))}; "
                  f"physical ranks/cards: {provenance.get('tp_size', 'unknown')}.",
                  "The primary metric is invocation span per op call; task work is the summed logical-task duration per op call.",
                  f"Op calls are aggregated across {provenance.get('tp_size', 'unknown')} physical ranks/cards. "
                  "AscendC and TD op calls are identical, so the table does not repeat a TD op calls column.", "",
                  "| Operator | AscendC span (us/op) | AscendC op calls | AscendC span total (ms) | AscendC span share | TD span (us/op) | TD span total (ms) | TD span share | TD/AscendC | AscendC task work (us/op) | TD task work (us/op) | Tasks A/TD |",
                  "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        rows = sorted(operator.get("operators", ()),
                      key=lambda item: -(item.get("ascendc_span_total_us") or 0))
        for row in rows:
            def number(key, percentage=False):
                value = row.get(key)
                return "n/a" if value is None else f"{value * 100:.2f}%" if percentage else f"{value:.3f}"
            ratio = row.get("op_span_ratio")
            ratio_text = "n/a" if ratio is None else f"{ratio:.3f}"
            lines.append(f"| {row['operator']} | {number('ascendc_op_span_per_call_us')} | "
                         f"{row.get('ascendc_instances', 'n/a')} | {number('ascendc_span_total_ms')} | "
                         f"{number('ascendc_span_total_share', percentage=True)} | "
                         f"{number('td_op_span_per_call_us')} | {number('td_span_total_ms')} | "
                         f"{number('td_span_total_share', percentage=True)} | {ratio_text} | "
                         f"{number('ascendc_task_work_per_call_us')} | "
                         f"{number('td_task_work_per_call_us')} | "
                         f"{row.get('ascendc_task_count', 'n/a')}/{row.get('td_task_count', 'n/a')} |")
        lines += operator_table_notes()
        mismatches = operator.get("tile_count_mismatches", [])
        if mismatches:
            lines += ["", "### Operators with different tile/task counts", "",
                      "| Operator | AscendC tasks | TD tasks | TD - AscendC | Raw operator name |",
                      "| :--- | ---: | ---: | ---: | :--- |"]
            for row in sorted(mismatches, key=lambda item: -abs(item.get('tile_count_delta', 0))):
                lines.append(f"| {row['operator']} | {row['ascendc_task_count']} | {row['td_task_count']} | "
                             f"{row.get('tile_count_delta', 0):+d} | {row.get('operator_raw_names', row['operator'])} |")
            lines += tile_table_notes()
    if pipeline is not None:
        lines += ["## End-to-end pipeline", "", "50-token prefill, 50 decode, 8 MTP steps; instrumentation OFF.", "",
                  "| Provider | Prefill ms | Cached TPOT ms | Decode mean ms | MTP phase ms | MTP sequence ms | Exit |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for provider in ("golden", "ascendc", "td"):
            row = pipeline.get(provider, {})
            ratios = row.get("ratios_vs_golden", {})
            values = []
            for key, value in pipeline_metric_values(row).items():
                if value is None:
                    values.append("n/a")
                    continue
                ratio = 1.0 if provider == "golden" else ratios.get(key)
                values.append(f"{value:.3f} ({ratio:.2f}×)" if ratio is not None else
                              f"{value:.3f} (diagnostic)")
            label = "Golden" if provider == "golden" else provider
            exit_code = row.get("exit_code", row.get("stage_status", {}).get("exit_code", "n/a"))
            lines.append(f"| {label} | " + " | ".join(values) + f" | {exit_code} |")
        lines += pipeline_table_notes()
        lines += ["", "Values in parentheses are multiples of the Golden row; Golden is fixed at 1.00×.", ""]
        incomplete = [provider for provider in ("golden", "ascendc", "td")
                      if provider in pipeline and not pipeline[provider].get("complete", False)]
        if incomplete:
            details = ", ".join(
                f"{provider}={len(pipeline[provider].get('calls', ()))}/153"
                for provider in incomplete)
            lines += ["", "PERFORMANCE INVALID: complete call records were not published ("
                      + details + "). The workload must be rerun; these values are diagnostic.", ""]
    accuracy_path = root / "accuracy.json"
    if accuracy_path.is_file():
        accuracy = json.loads(accuracy_path.read_text(encoding="utf-8"))
        lines += ["## Accuracy", "", f"Overall: **{'PASS' if accuracy.get('passed') else 'FAIL'}**", "",
                  "| Comparison | Result | Failed / checked tensors | Mismatched elements |",
                  "|---|---|---:|---:|"]
        for name, item in accuracy.get("comparisons", {}).items():
            lines.append(f"| {name} | {'PASS' if item.get('passed') else 'FAIL'} | "
                         f"{item.get('failed_tensors', 'n/a')} / {item.get('checked_tensors', 'n/a')} | "
                         f"{item.get('mismatched_elements', 'n/a')} |")
        lines += accuracy_table_notes(accuracy)
    report = destination / "report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[BENCHMARK_REPORT] {report}", flush=True)
    return report


def issue_ready(suite):
    return (suite.get("complete") is True and suite.get("workloads_complete") is True
            and suite.get("pipeline_calls_complete") is True
            and suite.get("analysis", {}).get("status") == "complete"
            and "operator_analysis_error" not in suite
            and all(suite.get(group, {}).get(job, {}).get("exit_code") == 0
                    and suite[group][job].get("status") in ("complete", "cached")
                    for group in ("stages", "workers") for job in ISSUE_WORKLOADS))


def create_gitcode_issue(root, report, repository, token):
    """Publish a completed report once, using a token supplied by the caller."""
    root = Path(root).resolve()
    suite = json.loads((root / "suite.json").read_text(encoding="utf-8"))
    if not issue_ready(suite):
        print("[GITCODE_ISSUE_SKIPPED] requires all five successful workloads, "
              "complete benchmark analysis, and complete pipeline call records", flush=True)
        return None
    marker = root / "gitcode-issue.json"
    report_text = Path(report).read_text(encoding="utf-8")
    report_digest = _canonical_hash(report_text)
    if marker.is_file():
        saved = json.loads(marker.read_text(encoding="utf-8"))
        if saved.get("repository") == repository and saved.get("report_sha256") == report_digest:
            print(f"[GITCODE_ISSUE_REUSE] {saved.get('html_url', saved.get('url', 'unknown'))}", flush=True)
            return saved
    token = (token or "").strip()
    if not token:
        message = "--create-issue requires GITCODE_TOKEN in the environment"
        write_json(root / "gitcode-issue-error.json", dict(repository=repository,
                                                         error=message, timestamp=utc_now()))
        print(f"[GITCODE_ISSUE_FAILED] {message}", file=sys.stderr, flush=True)
        raise RuntimeError(message)
    identity = suite.get("identity", {})
    title = datetime.fromisoformat(suite.get("finished_at") or utc_now()).astimezone(
        timezone(timedelta(hours=8))).strftime("%Y-%m-%d-%H-%M-%S")
    parts = repository.split("/")
    if len(parts) != 2 or not all(parts):
        raise ValueError("--gitcode-repo must have the form OWNER/REPO")
    owner, repo = parts
    payload = json.dumps({"repo": repo, "title": title, "body": report_text},
                         ensure_ascii=False).encode("utf-8")
    # https://docs.gitcode.com/docs/apis/post-api-v-5-repos-owner-issues
    endpoint = f"https://gitcode.com/api/v5/repos/{urllib.parse.quote(owner, safe='')}/issues"
    request = urllib.request.Request(endpoint, data=payload, method="POST", headers={
        "PRIVATE-TOKEN": token, "Content-Type": "application/json", "Accept": "application/json",
        "User-Agent": "glm52-benchmark/1"})
    try:
        # A POST is never retried: a transport failure can occur after creation.
        with urllib.request.urlopen(request, timeout=30, context=ssl._create_unverified_context()) as response:
            result = json.loads(response.read().decode("utf-8"))
        if not isinstance(result, dict) or not result.get("number"):
            raise ValueError("GitCode returned no issue number")
    except (urllib.error.URLError, OSError, ValueError) as error:
        if isinstance(error, urllib.error.HTTPError):
            detail = error.read().decode("utf-8", "replace")
            message = f"GitCode issue creation failed ({error.code}): {detail[:1000]}"
        else:
            message = f"GitCode issue creation failed: {error}"
        message = message.replace(token, "<redacted>")
        write_json(root / "gitcode-issue-error.json", dict(repository=repository, title=title,
                                                         error=message, timestamp=utc_now()))
        print(f"[GITCODE_ISSUE_FAILED] {message}", file=sys.stderr, flush=True)
        raise RuntimeError(message) from None
    saved = dict(repository=repository, title=title, number=result.get("number"),
                 html_url=result.get("html_url"), url=result.get("url"),
                 report_sha256=report_digest, identity=identity)
    write_json(marker, saved)
    (root / "gitcode-issue-error.json").unlink(missing_ok=True)
    print(f"[GITCODE_ISSUE_CREATED] {saved.get('html_url', saved.get('url', 'unknown'))}", flush=True)
    return saved


def _stage_hash_path(root, job):
    return Path(root) / "stage-hashes" / f"{job}.json"


def _stage_output_path(root, job):
    kind, variant = job.split("-", 1)
    return Path(root) / (f"operator-profile/{variant}" if kind == "profile"
                         else f"pipeline-{variant}")


def _remove_path(path):
    path = Path(path)
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def _clear_stage(root, job):
    _remove_path(Path(root) / f"worker-{job}")
    _remove_path(_stage_output_path(root, job))
    _remove_path(_stage_hash_path(root, job))


def _stage_reusable(root, suite, job, expected_hash):
    stage = suite.get("stages", {}).get(job, {})
    hash_path = _stage_hash_path(root, job)
    if stage.get("exit_code") != 0 or not hash_path.is_file():
        return False
    try:
        saved = json.loads(hash_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if saved.get("hash") != expected_hash:
        return False
    kind, variant = job.split("-", 1)
    output = _stage_output_path(root, job)
    for rank in range(int(suite.get("tp_size", 0))):
        rank_dir = output / f"rank_{rank}"
        status_path = rank_dir / "stage-status.json"
        if not status_path.is_file():
            return False
        try:
            if json.loads(status_path.read_text(encoding="utf-8")).get("exit_code") != 0:
                return False
        except (OSError, ValueError):
            return False
        required = ((output / "metrics" / f"rank_{rank}" / "prefill.json",)
                    if kind == "profile" else
                    (rank_dir / "performance.json", rank_dir / "manifest.json"))
        if any(not path.is_file() for path in required):
            return False
    return True


def _record_stage_hash(root, suite, job, identity):
    value = dict(schema_version=1, job=job, hash=_stage_hash(identity, job), identity=identity)
    write_json(_stage_hash_path(root, job), value)
    suite.setdefault("stages", {}).setdefault(job, {})["hash"] = value["hash"]


def _expected_pipeline_calls(module, conditions):
    expected = {(step, "prefill" if step == 0 else "decode")
                for step in range(int(conditions["decode_steps"]) + 1)}
    if conditions["mtp_steps"]:
        expected |= {(step, module._mtp_names(step)[1])
                     for step in range(int(conditions["decode_steps"]) + 1)}
        expected |= {(step, "mtp_sequence")
                     for step in range(int(conditions["decode_steps"]) + 1)}
    return expected


def _validate_performance_stage(directory, size, module):
    """Require every rank to publish the complete performance call set."""
    directory = Path(directory)
    try:
        state = json.loads((directory.parent / "pipeline" / "request" / "state.json").read_text())
        expected = _expected_pipeline_calls(module, state["conditions"])
    except (OSError, ValueError, KeyError) as error:
        return f"cannot load performance request identity: {error}"
    errors = []
    for rank in range(size):
        path = directory / f"rank_{rank}" / "performance.json"
        if not path.is_file():
            errors.append(f"rank {rank}: missing performance.json")
            continue
        try:
            calls = json.loads(path.read_text(encoding="utf-8")).get("calls", ())
            actual = {(int(call["step"]), str(call["phase"])) for call in calls}
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append(f"rank {rank}: invalid performance.json: {error}")
            continue
        if actual != expected or len(calls) != len(expected):
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            errors.append(f"rank {rank}: calls={len(calls)}/{len(expected)} missing={missing[:4]} extra={extra[:4]}")
    return "; ".join(errors) if errors else None


def main(argv=None):
    started_at = utc_now()
    opt, forwarded = options(sys.argv[1:] if argv is None else argv)
    if opt.analyze_only:
        path = opt.analyze_only.resolve()
        if (path / "suite.json").is_file():
            configure_root(opt.repo_root)
            module = pipeline()
            manifest = json.loads((path / "suite.json").read_text(encoding="utf-8"))
            tolerances = manifest.get("accuracy_tolerances", dict(atol=0.0, rtol=0.0))
            parser = argparse.ArgumentParser(allow_abbrev=False)
            parser.add_argument("--atol", type=float, default=tolerances["atol"])
            parser.add_argument("--rtol", type=float, default=tolerances["rtol"])
            tolerances = vars(parser.parse_args(forwarded))
            if not all(math.isfinite(value) and value >= 0 for value in tolerances.values()):
                parser.error("tolerances must be finite and nonnegative")
            if opt.analysis_worker:
                return _analyze_suite(path, module, opt, **tolerances)
            code = _run_analysis_with_watchdog(path, manifest, opt, **tolerances)
            report = Path(opt.outperf or manifest.get("outperf") or path) / "report.md"
            if opt.create_issue:
                create_gitcode_issue(path, report, opt.gitcode_repo, os.environ.get("GITCODE_TOKEN"))
            return code
        analyze(path)
        return 0
    configure_root(opt.repo_root)
    module = pipeline()
    required = ("_parser", "_validate", "_worker_command", "_run_logged", "_prepare_request",
                "_precompile_td_dispatches", "_device_timed_call", "_run_mtp_round", "_aggregate_performance",
                "_prepare_mtp_checkpoint", "_mtp_weights", "_model_args", "_model_dict", "_bridge",
                "_step_info", "_mtp_names", "_batch_key", "_save_outputs", "_port",
                "_LaunchHistory", "_Performance", "_ReplayInputs", "_check_artifact_location", "_hash",
                "_failure_details", "_worker", "_worker_environment", "_runtime_state")
    missing = [name for name in required if not callable(getattr(module, name, None))]
    if missing:
        raise RuntimeError(f"incompatible pipeline API: missing {missing}; repository files were not modified")
    parser = module._parser()
    parser.set_defaults(full_model=True, tokens=120, decode_steps=0, mtp_steps=0,
                        memory_sample_seconds=0, launch_timeout=1200)
    args = parser.parse_args(forwarded)
    if args.worker:
        if args.worker == "blockrt" and opt.suite_worker == "golden":
            return golden_worker(module, args)
        if args.worker != "td" or opt.variant is None or opt.suite_worker != "provider" or opt.workload is None:
            raise ValueError("invalid benchmark worker configuration")
        return provider_worker(module, args, opt)
    if not args.model_path:
        parser.error("--model-path is required")
    if (args.tokens, args.decode_steps, args.mtp_steps) != (120, 0, 0):
        parser.error("workloads are fixed: 120/0/0 operator profile and 50/50/8 pipelines")
    if (args.op_backends or args.td or args.generate_only or not args.performance or args.scope != "final"
            or args.actual_dir or args.force_golden or args.input_ids or args.rope_tables
            or not args.precompile_dispatch):
        parser.error("provider/workload/Golden overrides and disabling preparation are unsupported")
    if not math.isfinite(opt.ticks_per_us) or opt.ticks_per_us <= 0 or args.hardware != "950":
        parser.error("A5/950 and a positive finite --ticks-per-us are required")
    if "--full-model" not in forwarded and any(value == "--layers" or value.startswith("--layers=") for value in forwarded):
        args.full_model = False
    args.model_path = args.model_path.resolve()
    checkpoint = json.loads((args.model_path / "config.json").read_text(encoding="utf-8"))
    layers, _, _ = module._validate(args, checkpoint)
    latency_args = copy.copy(args)
    latency_args.tokens, latency_args.decode_steps, latency_args.mtp_steps = 50, 50, 8
    args.runtime_home = (args.runtime_home or Path(
        os.environ.get("MEGA_RUNTIME_HOME", str(ROOT.parent / "megakernel")))).resolve()
    if not opt.operator_only:
        module._validate(latency_args, checkpoint)
        latency_args.runtime_home = args.runtime_home
        golden_runtime = module._runtime_state(args.runtime_home)
    else:
        golden_runtime = None
    root = (opt.profile_root or ROOT / ".cache" / f"glm52-suite-{time.time_ns()}").resolve()
    cache = opt.compile_cache_dir.resolve() if opt.compile_cache_dir else None
    if not os.environ.get("MEGA_KERNEL_HOME"):
        raise RuntimeError("activate the prepared TD environment (MEGA_KERNEL_HOME required)")
    module._check_artifact_location(root, args.model_path, Path(os.environ["MEGA_KERNEL_HOME"]))
    if golden_runtime is not None:
        module._check_artifact_location(root, args.runtime_home)
    if cache is not None:
        protected = [args.model_path, Path(os.environ["MEGA_KERNEL_HOME"])]
        if golden_runtime is not None:
            protected.append(args.runtime_home)
        module._check_artifact_location(cache, *protected)
        if cache.is_relative_to(root) or root.is_relative_to(cache):
            raise ValueError("persistent compile cache and result directory must be separate")
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True).stdout.strip()
    if not revision:
        raise RuntimeError(f"cannot resolve current TD commit under {ROOT}")
    td_override = opt.td_commit or os.environ.get("TD_COMMIT")
    td_revision = (_git_revision(ROOT, "TD", td_override) if td_override
                   else _git_parent_revision(ROOT, "TD"))
    ascendc_revision = _git_revision(args.runtime_home, "AscendC",
                                     opt.ascendc_commit or os.environ.get("ASCENDC_COMMIT"))
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    identity = dict(current_commit=revision, td_commit=td_revision,
                    ascendc_commit=ascendc_revision, script_sha256=script_sha,
                    tp_size=args.tp_size, layers=layers,
                    checkpoint_sha256=module._hash(args.model_path / "config.json"),
                    capacity=args.capacity, token_id=args.token_id, hardware=args.hardware,
                    device_id=args.device_id, ticks_per_us=opt.ticks_per_us,
                    workloads=dict(operator=(120, 0, 0), pipeline=(50, 50, 8)))
    benchmark_hash = _canonical_hash(identity)
    root_exists = root.exists()
    if root_exists:
        suite_path = root / "suite.json"
        if not suite_path.is_file():
            raise ValueError(f"output directory exists but is not a resumable benchmark: {root}")
        previous = json.loads(suite_path.read_text(encoding="utf-8"))
        if previous.get("benchmark_hash") != benchmark_hash:
            # Do not mix outputs produced by different source/runtime identities.
            for child in tuple(root.iterdir()):
                if child.name not in {".gitkeep"}:
                    _remove_path(child)
            root_exists = False
            print(f"[SUITE_RESET] benchmark hash changed: {previous.get('benchmark_hash')} -> {benchmark_hash}",
                  flush=True)
    root.mkdir(parents=True, exist_ok=True)
    if root_exists:
        suite = json.loads((root / "suite.json").read_text(encoding="utf-8"))
        suite.update(outperf=str(opt.outperf.resolve()) if opt.outperf else suite.get("outperf"),
                     identity=identity, benchmark_hash=benchmark_hash,
                     accuracy_mode=opt.accuracy_mode, analysis_timeout=opt.analysis_timeout)
    else:
        suite = dict(schema_version=5, revision=revision, repo_root=str(ROOT), argv=forwarded,
                     identity=identity, benchmark_hash=benchmark_hash,
                     outperf=str(opt.outperf.resolve()) if opt.outperf else None,
                     script_sha256=script_sha, tp_size=args.tp_size, layers=layers,
                     golden_runtime=golden_runtime, golden_workers=int(not opt.operator_only),
                     td_target_weight_loads_per_rank=2 if opt.operator_only or opt.pipeline_only else 4,
                     td_compile_cache=str(cache) if cache is not None else os.environ.get("TRITON_CACHE_DIR"),
                     accuracy_tolerances=dict(atol=args.atol, rtol=args.rtol),
                     accuracy_mode=opt.accuracy_mode, analysis_timeout=opt.analysis_timeout,
                     workers={}, stages={})
    suite.setdefault("started_at", started_at)
    suite["finished_at"] = None
    write_json(root / "suite.json", suite)
    prepared = {}
    for name, settings in (("operator-profile", args), ("pipeline", latency_args)):
        if name == "pipeline" and opt.operator_only:
            continue
        if name == "operator-profile" and opt.pipeline_only:
            continue
        state = dict(format="glm52-benchmark-suite-v2", layers=layers,
            checkpoint_layers=int(checkpoint["num_hidden_layers"]), tp_size=args.tp_size,
            tokens=[args.token_id] * settings.tokens, capacity=args.capacity,
            decode_steps=settings.decode_steps, mtp_steps=settings.mtp_steps, scope="final", hardware=args.hardware)
        request = root / name / "request"
        if not ((request / "state.json").is_file() and (request / "request.pt").is_file()):
            module._prepare_request(settings, checkpoint, state, request)
        else:
            saved = json.loads((request / "state.json").read_text(encoding="utf-8"))
            if saved.get("conditions") != state:
                raise ValueError(f"saved request identity differs for {request}; remove it to restart")
        prepared[name] = request
    if not opt.operator_only:
        latency_args.mtp_model_path = root / "mtp-checkpoint"
        if not (latency_args.mtp_model_path / "config.json").is_file():
            module._prepare_mtp_checkpoint(args.model_path, checkpoint, latency_args.mtp_model_path)
    profile_root = root / "operator-profile"
    if not opt.pipeline_only:
        write_json(profile_root / "run.json", dict(revision=revision or None, identity=identity, tp_size=args.tp_size,
            layers=layers, tokens=120, decode_steps=0, mtp_steps=0, hardware=args.hardware,
            npu_model="A5/950", golden_workers=0,
            request_sha256=module._hash(prepared["operator-profile"] / "request.pt")))
    with ExitStack() as resources:
        if not opt.operator_only:
            resources.callback(shutil.rmtree, latency_args.mtp_model_path, ignore_errors=True)
        golden_cache = None
        if not opt.operator_only and opt.golden_cache_dir is not None:
            golden_cache = validate_golden_cache(opt.golden_cache_dir,
                                                 prepared["pipeline"], args.tp_size)
            if golden_cache == root or root.is_relative_to(golden_cache):
                raise ValueError("Golden cache must be outside the new result directory")
            link = root / "pipeline-golden"
            if link.exists() or link.is_symlink():
                if not link.is_symlink() or link.resolve() != golden_cache:
                    raise ValueError(f"pipeline-golden already points somewhere else: {link}")
            else:
                os.symlink(golden_cache, link, target_is_directory=True)
            suite["golden_cache"] = str(golden_cache)
            write_json(root / "suite.json", suite)
        elif suite.get("golden_cache"):
            golden_cache = validate_golden_cache(suite["golden_cache"],
                                                 prepared["pipeline"], args.tp_size)
            link = root / "pipeline-golden"
            if not link.exists() and not link.is_symlink():
                os.symlink(golden_cache, link, target_is_directory=True)
        elif opt.pipeline_only:
            raise ValueError("--pipeline-only requires --golden-cache-dir with a validated Golden result")
        return run_suite(module, root, suite, prepared, args, latency_args, opt, cache, identity)


def run_suite(module, root, suite, prepared, args, latency_args, opt, cache, identity):
    profile_root = root / "operator-profile"
    jobs = [] if opt.pipeline_only else [(variant, "profile") for variant in VARIANTS]
    if not opt.operator_only:
        if not suite.get("golden_cache"):
            jobs.append(("golden", "pipeline"))
        jobs += [(variant, "pipeline") for variant in VARIANTS]
    if suite.get("golden_cache"):
        suite["stages"]["pipeline-golden"] = dict(status="cached", exit_code=0,
                                                    instrumentation=False,
                                                    cache=suite["golden_cache"])
        _record_stage_hash(root, suite, "pipeline-golden", identity)
        suite["workers"]["pipeline-golden"] = dict(status="cached", exit_code=0,
                                                    cache=suite["golden_cache"])
        write_json(root / "suite.json", suite)
    for variant, kind in jobs:
        job = f"{kind}-{variant}"
        expected_hash = _stage_hash(identity, job)
        if _stage_reusable(root, suite, job, expected_hash):
            suite["stages"][job].update(status="cached", hash=expected_hash)
            suite["workers"].setdefault(job, {}).update(status="cached", exit_code=0,
                                                        hash=expected_hash)
            write_json(root / "suite.json", suite)
            print(f"[SUITE_STAGE_REUSE] {job} hash={expected_hash[:16]}", flush=True)
            continue
        # A stage without the current identity is never mixed with a new run.
        _clear_stage(root, job)
        destination = root / f"worker-{job}"
        destination.mkdir(parents=True, exist_ok=True)
        case = prepared["operator-profile" if kind == "profile" else "pipeline"]
        golden = variant == "golden"
        settings = args if kind == "profile" else latency_args
        folder = root / "operator-profile" / variant if kind == "profile" else root / f"pipeline-{variant}"
        command = module._worker_command(settings, "blockrt" if golden else "td", case,
                                         folder if golden else destination)
        command[command.index(str(PIPELINE.resolve()))] = str(Path(__file__).resolve())
        command += ["--repo-root", str(ROOT), "--suite-worker", "golden" if golden else "provider"]
        if not golden:
            command += ["--variant", variant, "--workload", kind, "--ticks-per-us", str(opt.ticks_per_us)]
        base_env = module._worker_environment(settings, "blockrt", folder) if golden else os.environ
        env = dict(base_env, ENABLE_PROFILE="OFF",
            ENABLE_PROFILE_AICORE="ON" if kind == "profile" else "OFF",
            PROFILE_FILTER_LEVEL="0", GLM52_OP_PROFILE_ROOT=str(profile_root), GLM52_SUITE_ROOT=str(root),
            GLM52_TRACE_REPLAY="0", TD_PROFILE_METADATA_DIR=str(destination / "profile-metadata"))
        if not golden:
            if cache is not None:
                env["TRITON_CACHE_DIR"] = str(cache)
            env["PYTHONPATH"] = str(ROOT / "python") + os.pathsep + env.get("PYTHONPATH", "")
        stage = dict(status="running", instrumentation=kind == "profile")
        suite["stages"][job] = stage
        worker = dict(command=command, status="running")
        suite["workers"][job] = worker
        write_json(root / "suite.json", suite)
        print(f"[SUITE_WORKER] {job}: {shlex.join(command)}", flush=True)
        started = time.monotonic()
        try:
            status = module._run_logged(command, destination if golden else ROOT,
                env, destination / "td.log", args.timeout, args.heartbeat_seconds,
                launch_timeout=0 if golden else args.launch_timeout, verbose=args.verbose)
            worker.update(exit_code=status, status="complete" if status == 0 else "failed")
            if status:
                worker["errors"] = module._failure_details(destination / "td.log")
        except (OSError, RuntimeError, TimeoutError) as error:
            worker.update(exit_code=1, status="failed", errors=[str(error)])
        worker["wall_seconds"] = time.monotonic() - started
        ranks = []
        for rank in range(args.tp_size):
            path = folder / f"rank_{rank}" / "stage-status.json"
            ranks.append(json.loads(path.read_text()) if path.is_file() else
                         dict(exit_code=1, errors=[f"rank {rank} did not complete this workload"]))
        code = int(any(item["exit_code"] for item in ranks) or worker["exit_code"] != 0)
        if not code and kind == "pipeline":
            performance_error = _validate_performance_stage(folder, args.tp_size, module)
            if performance_error:
                code = 1
                worker.update(exit_code=1, status="failed")
                worker.setdefault("errors", []).append(performance_error)
                print(f"[SUITE_PERFORMANCE_INVALID] {job}: {performance_error}",
                      file=sys.stderr, flush=True)
        stage.update(exit_code=code, status="failed" if code else "complete", ranks=ranks,
                     worker_log=str(destination / "td.log"))
        if code:
            errors = list(dict.fromkeys(error for item in ranks for error in item.get("errors", ())))
            errors.extend(worker.get("errors", ()))
            print(f"[SUITE_STAGE_FAILED] {job}: "
                  f"{errors[0] if errors else 'see worker log'}; log={destination / 'td.log'}", flush=True)
            suite["finished_at"] = utc_now()
            write_json(root / "suite.json", suite)
            print(f"[SUITE_ABORT] stopping after failed stage {job}", file=sys.stderr, flush=True)
            return 1
        _record_stage_hash(root, suite, job, identity)
        write_json(root / "suite.json", suite)
    code = _run_analysis_with_watchdog(root, suite, opt, atol=args.atol, rtol=args.rtol)
    report = Path(opt.outperf or suite.get("outperf") or root) / "report.md"
    if opt.create_issue:
        create_gitcode_issue(root, report, opt.gitcode_repo, os.environ.get("GITCODE_TOKEN"))
    print(f"[SUITE_DONE] complete={suite['complete']} output={root}", flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
