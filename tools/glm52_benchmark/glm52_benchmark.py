#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Standalone GLM5.2 benchmark: task and pipeline comparison: 120-token prefill, 3500-token KV prefix, 1500 accepted outputs, 7 MTP steps.

The AscendC and TD configurations use their selected RMSNorm providers.
AscendC provides the operator reference requests. Golden provides the pipeline reference.
The five stages are resumable by source/runtime identity. Copy this Python file
anywhere and select the checkout with --repo-root.
"""
from __future__ import annotations

import argparse
import copy
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import csv
from contextlib import ExitStack
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
import math
import multiprocessing
import os
from pathlib import Path
import shlex
import shutil
import signal
import ssl
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(os.environ.get("GLM52_PROFILE_REPO_ROOT", Path.cwd())).resolve()
for _candidate in Path(__file__).resolve().parents:
    if (_candidate / "python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py").is_file():
        ROOT = _candidate
        break
PIPELINE = ROOT / "python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py"
VARIANTS = ("ascendc", "td")
ISSUE_WORKLOADS = ("profile-ascendc", "profile-td", "pipeline-golden",
                   "pipeline-ascendc", "pipeline-td")
PROFILE_WORKLOAD = (120, 250, 7)
PIPELINE_WORKLOAD = (120, 250, 7)
PROFILE_PHASES = {
    "prefill": "Prefill",
    "decode": "Target verify-shaped decode",
    "mtp_fused_extend": "MTP fused extend",
}


def profile_captures(phase, workload, samples=None):
    _, decodes, steps = workload
    if phase == "prefill":
        return [(0, "prefill.json")]
    if samples is None or samples == 0:
        selected = range(1, decodes + 1) if phase == "decode" else range(decodes + 1)
    elif decodes:
        count = min(samples, decodes)
        selected = [(index * decodes + count - 1) // count for index in range(1, count + 1)]
    else:
        selected = [] if phase == "decode" else [0]
    return [(step, f"{phase}_{step}.json") for step in selected] if phase == "decode" or steps else []


def profile_analysis_path(root, phase):
    base = root / "analysis"
    return base if phase == "prefill" else base / phase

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
            "本表测量开启 AICore 插装的算子耗时，两边均在 TD 框架内运行。"
            "这里的 op 指 adapter 调用实例，task/tile 指 native op 的"
            "逻辑调度单元，worker 指实际执行 lane。不同 tiling 的 task 数可以不同。"
            "op span 描述单次调用的首尾窗口，调用窗口之间可能重叠。"
            "插装与端到端均使用 120-token Prefill、3500-token KV 前缀、1500 接受输出、7 步 MTP；每轮 Verify 为 8 行，共 250 轮。端到端关闭插装。", ""]


def tile_table_notes():
    return ["", "**Tile/task 差异表逐列说明**", "",
            "- **Operator** 沿用算子主表的 adapter 显示名。",
            "- **AscendC tasks** 统计 AscendC 配置在所有 rank 的实测逻辑 task 总数。",
            "- **TD tasks** 在 TD 配置下按相同规则计数。",
            "- **TD - AscendC** 等于 TD tasks 减去 AscendC tasks，正值表示 TD 实际执行的 task 更多，单位为个。",
            "- **Raw operator name** 保留转换显示名前的 adapter 语义标签。原始 capture labels 另用 `task_type` 记录 native task 类型。", "",
            "本表按实测逻辑 task 总数之差筛选。tiling、native 节点数和 callback 跳过都可能改变计数。"
            "布局差异可查逐调用的 tile 明细，调用数差异可查 `count_match`，精度结果见精度表。", ""]


def pipeline_table_notes(*, fused_mtp, accuracy_column=False, serving=False):
    notes = ["", "**端到端表逐列说明与计时边界**", "",
             "- **Provider** 标明执行配置。Golden 走参考 BlockRT 模型，ascendc 走 TD 框架的 AscendC 算子配置"
             "td 走 TD 框架的 TD 算子配置。",
             ("- **Prefill ms** 测量预热后的 120-token target prefill；虚拟长 KV 填充在计时外。" if serving else
              "- **Prefill ms** 测量预热后的一次 50-token target prefill，单位毫秒。冷启动 TTFT 的统计口径还会涉及准备与启动开销。"),
             "- **Target verify window ms / Cached TPOT ms** 统计共同命中图缓存的 8-row verify-shaped target 调用，单位毫秒/次；它用于模拟 run_td.sh 默认的 7-step Verify/MTP 窗口，不能当作单个输出 token 的耗时。"]
    if fused_mtp:
        notes += ["- **MTP fused extend ms** 统计共同命中图缓存的 `forward_mtp_fused_extend()` 调用，"
                  "每次包含 7 步 draft，首个 target window 为 8 行，单位毫秒/次。MTP 输入在计时前准备。"]
    else:
        notes += ["- **MTP decode phase ms** 统计共同命中图缓存的 hidden-only `forward_mtp_phase` decode 调用，"
                  "单位毫秒/次。",
                  "- **MTP sequence ms** 统计共同命中图缓存的 `forward_mtp_sequence` 调用。"
                  "每次包含完整的 8 步 draft，单位毫秒/次。"]
    if accuracy_column:
        notes += ["- **Accuracy** 显示本行对 Golden 的输出比较结果。Golden 行标记为 `reference`。"]
    notes += ["- **Exit** 记录 workload 阶段状态码，0 表示执行阶段成功。缺失完整计时记录会被校验为阶段失败。"
              "数值精度由精度表记录。", "",
              "每次调用先取最慢 rank 的耗时。表中各实现使用相同的 step、phase、输入行数、K 和计时来源。"
              "除准备后的 Prefill 外，所有样本均要求参与比较的实现已经运行过对应图。"
              "Target 计时包含 replay 输入更新和模型 API 调用。"
              "全量 Decode 均值可在 `pipeline-performance.json` 的 `decode_all` 中查看。",
              "括号内是相对 Golden 的倍数。`n/a` 表示没有可比样本。", ""]
    return notes


def accuracy_table_notes(accuracy, *, max_error=False):
    notes = ["", "**精度表逐列说明**", "",
             "- **Comparison / Accuracy comparison** 按 `候选-vs-参考` 命名。profile 对比两套配置在 AscendC 请求下的输出，"
             "pipeline 比较报告所列工作负载的配置配对；target verify-shaped decode 使用 8 行输入。",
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
    factory = getattr(module, "get_pipeline_api", None)
    if factory is None:
        raise RuntimeError("pipeline lacks public API v1; update the selected --repo-root checkout")
    api = factory(1)
    if not hasattr(api, "fused_mtp_outputs"):
        raise RuntimeError("the selected pipeline API v1 lacks fused MTP profiling support")
    return api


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
    parser.add_argument("--td-commit", help="TD source commit used in the resumable identity (default: current HEAD)")
    parser.add_argument("--ascendc-commit", help="AscendC runtime commit used in the resumable identity")
    parser.add_argument("--accuracy-mode", choices=("summary", "full"), default="summary",
                        help="accuracy comparison mode; summary is chunked and is the default")
    parser.add_argument("--accuracy-cpu-threads", type=int, default=1,
                        help="CPU threads in the isolated accuracy/report process (default: 1)")
    parser.add_argument("--analysis-timeout", type=float, default=1800.0,
                        help="maximum seconds for post-worker accuracy/statistics analysis")
    parser.add_argument("--operator-analysis-workers", type=int, default=8,
                        help="maximum CPU processes for operator statistics (default: 8, bounded by physical ranks)")
    parser.add_argument("--export-operator-details", action="store_true",
                        help="also export full task and invocation CSVs during analysis (default: aggregates only)")
    parser.add_argument("--profile-samples", type=int, default=10,
                        help="uniform operator captures per Decode/MTP phase (default: 10; 0: every call)")
    parser.add_argument("--analysis-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--serving-workload", action="store_true", default=True,
                        help="120-token prefill, synthetic 3500-token KV prefix / 1500 accepted outputs")
    parser.add_argument("--create-issue", action="store_true",
                        help="after a complete run, publish report.md as a GitCode issue")
    parser.add_argument("--gitcode-repo", default="Timi3/ascend-profiling-info",
                        help="GitCode owner/repository for --create-issue")
    parser.add_argument("--variant", choices=VARIANTS, help=argparse.SUPPRESS)
    parser.add_argument("--suite-worker", choices=("provider", "golden"), help=argparse.SUPPRESS)
    parser.add_argument("--workload", choices=("profile", "pipeline"), help=argparse.SUPPRESS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--operator-only", action="store_true", help="run only the instrumented 120/3500/1500/7 workload")
    mode.add_argument("--pipeline-only", action="store_true", help="run only the three uninstrumented 120/3500/1500/7 workloads")
    if "--help" in argv or "-h" in argv:
        parser.print_help()
        print("\nInput/device options (baseline: prefill=120, KV prefix=3500, accepted outputs=1500, MTP=7; 250 verify rounds):")
    opt, forwarded = parser.parse_known_args(argv)
    if not math.isfinite(opt.analysis_timeout) or opt.analysis_timeout <= 0:
        parser.error("--analysis-timeout must be finite and positive")
    if opt.accuracy_cpu_threads < 1:
        parser.error("--accuracy-cpu-threads must be positive")
    if opt.operator_analysis_workers < 1:
        parser.error("--operator-analysis-workers must be positive")
    if opt.profile_samples < 0:
        parser.error("--profile-samples must be nonnegative")
    return opt, forwarded


def launch_summary(document, *, phase="prefill", step=0, workload=(120, 0, 0), details=True):
    tokens, decodes, mtp_steps = workload
    rows = {"prefill": tokens, "decode": mtp_steps + 1 if mtp_steps else 1,
            "mtp_fused_extend": mtp_steps + 1}[phase]
    schema = document.get("schema_version")
    legacy = schema == 1 and (workload, phase, step) == ((120, 0, 0), "prefill", 0)
    if (document.get("phase") != phase
            or (document.get("tokens"), document.get("decode_steps"), document.get("mtp_steps")) != workload
            or not (legacy or (schema == 2 and document.get("step") == step
                               and document.get("rows_in_call") == rows))):
        raise ValueError(f"capture does not match workload {tokens}/{decodes}/{mtp_steps} for {phase} step {step}")
    tick = document["ticks_per_us"]
    if not math.isfinite(tick) or tick <= 0:
        raise ValueError("invalid tick frequency")
    labels = {int(key): value for key, value in document["labels"].items()}
    if any(label.get("requested_provider", label["provider"]) != document["variant"]
           for label in labels.values()):
        raise ValueError("operator provider policy differs from the capture variant")
    rows = document["rows"]
    if not rows:
        raise ValueError("empty capture")
    # Aggregate intervals directly, retaining only one record per logical
    # task rather than nested lists of all cube/vector worker records.
    by_invocation = {}
    for label in labels.values():
        key = (label["operator"], label["invocation"])
        by_invocation.setdefault(key, dict(provider=label["provider"], tasks={}, records=0,
                                           begin=None, end=None))
    network_begin, network_end = None, None
    for worker, op, tile, begin, end in rows:
        if end < begin:
            raise ValueError("negative task interval")
        label = labels[op]
        invocation = by_invocation[label["operator"], label["invocation"]]
        invocation["records"] += 1
        invocation["begin"] = begin if invocation["begin"] is None else min(invocation["begin"], begin)
        invocation["end"] = end if invocation["end"] is None else max(invocation["end"], end)
        network_begin = begin if network_begin is None else min(network_begin, begin)
        network_end = end if network_end is None else max(network_end, end)
        key = (op, tile)
        task = invocation["tasks"].get(key)
        if task is None:
            invocation["tasks"][key] = [begin, end, 1]
        else:
            task[0], task[1], task[2] = min(task[0], begin), max(task[1], end), task[2] + 1
    envelope = (network_end - network_begin) / tick
    if envelope <= 0:
        raise ValueError("empty network envelope")
    instances, logical_tasks = [], []
    for (name, invocation), value in by_invocation.items():
        tasks = value["tasks"]
        span = (value["end"] - value["begin"]) / tick if tasks else 0.0
        duration_sum = 0.0
        for (op_id, tile_id), (begin, end, records) in tasks.items():
            duration = (end - begin) / tick
            duration_sum += duration
            if details:
                logical_tasks.append(dict(operator=name, invocation=invocation, op_id=op_id,
                    tile_id=tile_id, duration_us=duration, worker_records=records,
                    begin_tick=begin, end_tick=end))
        instances.append(dict(operator=name, invocation=invocation, span_us=span,
                              provider=value["provider"], task_count=len(tasks),
                              task_duration_sum_us=duration_sum,
                              worker_records=value["records"], skipped=not tasks))

    return dict(network_span_us=envelope, instances=instances, tasks=logical_tasks)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze_profile(root, *, accuracy=None, workers=8, details=False, progress=None):
    run = json.loads((root / "run.json").read_text(encoding="utf-8"))
    workload = tuple(run[key] for key in ("tokens", "decode_steps", "mtp_steps"))
    errors = []
    for phase in PROFILE_PHASES:
        if not profile_captures(phase, workload, run.get("profile_samples")):
            continue
        # A failed reanalysis must not leave the previous summary in report.md.
        (profile_analysis_path(root, phase) / "summary.json").unlink(missing_ok=True)
        try:
            analyze(root, phase=phase, workload=workload, accuracy=accuracy,
                    workers=workers, details=details, progress=progress)
        except (OSError, ValueError) as error:
            errors.append(f"{phase}: {error}")
    if errors:
        raise ValueError(" | ".join(errors))


def _operator_rank(job):
    """Analyze one rank, keeping at most one decoded capture in memory."""
    root, phase, workload, rank, scratch, details, samples = job
    root, scratch = Path(root), Path(scratch)
    result = {}
    completed = records = 0
    started = time.monotonic()
    last_log = started
    total = len(VARIANTS) * len(profile_captures(phase, workload, samples))
    for variant in VARIANTS:
        operators, captures = {}, []
        with ExitStack() as stack:
            task_writer = instance_writer = None
            if details:
                task_stream = stack.enter_context((scratch / f"{variant}-{rank}-tasks.csv").open(
                    "w", encoding="utf-8", newline=""))
                instance_stream = stack.enter_context((scratch / f"{variant}-{rank}-instances.csv").open(
                    "w", encoding="utf-8", newline=""))
            for step, filename in profile_captures(phase, workload, samples):
                path = root / variant / "metrics" / f"rank_{rank}" / filename
                with path.open(encoding="utf-8") as source:
                    document = json.load(source)
                if document["rank"] != rank or document["variant"] != variant:
                    raise ValueError(f"wrong capture identity in {path}")
                summary = launch_summary(document, phase=phase, step=step,
                                         workload=workload, details=details)
                records += len(document["rows"])
                del document
                for item in summary["instances"]:
                    value = operators.setdefault(item["operator"], dict(
                        rank=rank,
                        span_us=0.0, task_count=0, task_duration_sum_us=0.0,
                        instances=0, providers=[], skipped=0, calls={}))
                    value["span_us"] += item["span_us"]
                    value["task_count"] += item["task_count"]
                    value["task_duration_sum_us"] += item["task_duration_sum_us"]
                    value["instances"] += 1
                    value["skipped"] += item["skipped"]
                    if item["provider"] not in value["providers"]:
                        value["providers"].append(item["provider"])
                    value["calls"][step] = value["calls"].get(step, 0) + 1
                if details:
                    for item in summary["tasks"]:
                        if task_writer is None:
                            task_writer = csv.writer(task_stream)
                            task_writer.writerow(("rank", "step", *item))
                        task_writer.writerow((rank, step, *item.values()))
                    for item in summary["instances"]:
                        if instance_writer is None:
                            instance_writer = csv.writer(instance_stream)
                            instance_writer.writerow(("rank", "step", *item))
                        instance_writer.writerow((rank, step, *item.values()))
                captures.append(dict(rank=rank, step=step, network_span_us=summary["network_span_us"]))
                del summary
                completed += 1
                elapsed = time.monotonic() - started
                # Each rank owns its file; atomic replacement prevents partial reads.
                pending = scratch / f"progress-{rank}.tmp"
                write_json(pending, dict(rank=rank, provider=variant, step=step, completed=completed,
                    expected=total, records=records, records_per_second=records / max(elapsed, .001)))
                for attempt in range(50):
                    try:
                        pending.replace(scratch / f"progress-{rank}.json")
                        break
                    except PermissionError:
                        # Windows may briefly hold the target open in the
                        # supervisor; POSIX replacement does not need retries.
                        if attempt == 49:
                            raise
                        time.sleep(.01)
                if time.monotonic() - last_log >= 5 or completed == total:
                    print(f"[OP_ANALYSIS_RANK] phase={phase} provider={variant} rank={rank} step={step} "
                          f"files={completed}/{total} records={records} records_per_second={records / max(elapsed, .001):.0f}",
                          flush=True)
                    last_log = time.monotonic()
        result[variant] = dict(operators=operators, captures=captures)
    path = scratch / f"rank-{rank}.json"
    write_json(path, result)
    return str(path)


def _operator_progress(scratch, phase, ranks, workers, progress):
    states = []
    for rank in range(ranks):
        path = scratch / f"progress-{rank}.json"
        if path.exists():
            try:
                states.append(json.loads(path.read_text(encoding="utf-8")))
            except PermissionError:
                # A Windows rename can overlap this read. Progress is advisory;
                # the final rank result is still mandatory and validated.
                continue
    done = sum(item["completed"] for item in states)
    expected = max((item["expected"] for item in states), default=0) * ranks
    records = sum(item["records"] for item in states)
    active = ",".join(f"r{x['rank']}:{x['provider']}:{x['step']}" for x in states)
    message = (f"operator-statistics:{phase}:files={done}/{expected}:records={records}:"
               f"workers={workers}:" + active)
    if progress:
        progress(message)
    print(f"[OP_ANALYSIS_PROGRESS] {message}", flush=True)


def _merge_detail_csv(destination, scratch, variant, ranks, kind):
    """Copy rank shards in a fixed order without parsing millions of CSV rows."""
    with destination.open("w", encoding="utf-8-sig", newline="") as output:
        header = None
        for rank in range(ranks):
            with (scratch / f"{variant}-{rank}-{kind}.csv").open(encoding="utf-8", newline="") as source:
                first = source.readline()
                if not first:
                    continue
                if header is None:
                    header = first
                    output.write(first)
                elif first != header:
                    raise ValueError("inconsistent operator detail columns")
                shutil.copyfileobj(source, output)


def analyze(root, *, phase="prefill", workload=(120, 0, 0), accuracy=None,
            workers=8, details=False, progress=None):
    root = Path(root).resolve()
    run = json.loads((root / "run.json").read_text(encoding="utf-8"))
    physical_tp = int(run.get("physical_tp_size", run["tp_size"]))
    worker_count = min(workers, physical_tp)
    if worker_count < 1:
        raise ValueError("operator analysis requires positive workers and physical ranks")
    summaries = {variant: [] for variant in VARIANTS}
    groups = {variant: defaultdict(list) for variant in VARIANTS}
    destination = profile_analysis_path(root, phase)
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".operator-analysis-", dir=destination) as temporary:
        scratch = Path(temporary)
        jobs = [(str(root), phase, workload, rank, str(scratch), details, run.get("profile_samples")) for rank in range(physical_tp)]
        print(f"[OP_ANALYSIS_START] phase={phase} ranks={physical_tp} processes={worker_count} details={details}", flush=True)
        if worker_count == 1:
            for job in jobs:
                _operator_rank(job)
                _operator_progress(scratch, phase, physical_tp, worker_count, progress)
        else:
            # Spawn avoids inheriting Torch's CPU thread pool or device state.
            # Only paths and small job descriptions cross the process boundary.
            with ProcessPoolExecutor(max_workers=worker_count,
                                     mp_context=multiprocessing.get_context("spawn")) as pool:
                pending = {pool.submit(_operator_rank, job) for job in jobs}
                while pending:
                    finished, pending = wait(pending, timeout=2, return_when=FIRST_COMPLETED)
                    for future in finished:
                        future.result()  # Missing/corrupt rank data must fail the analysis.
                    _operator_progress(scratch, phase, physical_tp, worker_count, progress)
        for rank in range(physical_tp):
            result = json.loads((scratch / f"rank-{rank}.json").read_text(encoding="utf-8"))
            for variant in VARIANTS:
                summaries[variant].extend(result[variant]["captures"])
                for name, value in result[variant]["operators"].items():
                    groups[variant][name].append(value)
        for variant in VARIANTS:
            for kind in ("tasks", "instances"):
                path = destination / f"{variant}_{kind}.csv"
                if details:
                    _merge_detail_csv(path, scratch, variant, physical_tp, kind)
                else:
                    path.unlink(missing_ok=True)  # Do not advertise stale optional detail.
    rows = []
    networks = {variant: sum(item["network_span_us"] for item in summaries[variant]) for variant in VARIANTS}
    for name in sorted(set(groups["ascendc"]) | set(groups["td"])):
        row = {"operator": name}
        for variant in VARIANTS:
            ranks = groups[variant].get(name, [])
            total = sum(item["span_us"] for item in ranks)
            count = sum(item["instances"] for item in ranks)
            task_count = sum(item["task_count"] for item in ranks)
            task_duration = sum(item["task_duration_sum_us"] for item in ranks)
            row[f"{variant}_perf_us"] = task_duration / task_count if task_count else None
            row[f"{variant}_span_share"] = total / networks[variant] if count else None
            row[f"{variant}_task_count"] = task_count
            row[f"{variant}_task_duration_sum_us"] = task_duration
            row[f"{variant}_instances"] = count
            row[f"{variant}_providers"] = "/".join(sorted({p for item in ranks for p in item["providers"]}))
            row[f"{variant}_op_span_per_call_us"] = total / count if count else None
            row[f"{variant}_task_work_per_call_us"] = task_duration / count if count else None
            row[f"{variant}_span_sum_us"] = total
            rank_totals = [item["span_us"] for item in ranks] + [0.0] * (physical_tp - len(ranks))
            row[f"{variant}_op_total_ms"] = total / physical_tp / 1000 if count else None
            row[f"{variant}_op_total_min_ms"] = min(rank_totals) / 1000 if count else None
            row[f"{variant}_op_total_max_ms"] = max(rank_totals) / 1000 if count else None
            row[f"{variant}_task_total_ms"] = task_duration / physical_tp / 1000 if count else None
            row[f"{variant}_skipped_instances"] = sum(item["skipped"] for item in ranks)
        row["count_match"] = ({item["rank"]: item["calls"] for item in groups["ascendc"].get(name, [])} ==
                              {item["rank"]: item["calls"] for item in groups["td"].get(name, [])})
        rows.append(row)
    if not rows:
        raise ValueError("no operators to compare")
    for row in rows:
        row["operator_raw_names"] = row["operator"]
        row["operator"] = display_operator_name(row["operator"])
        if row["td_providers"] == "ascendc":
            row["operator"] += " (AscendC fallback)"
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
    destination = profile_analysis_path(root, phase)
    destination.mkdir(parents=True, exist_ok=True)
    write_csv(destination / "operators.csv", rows)
    tile_mismatches = [row for row in rows if not row["tile_count_match"]]
    report = dict(schema_version=4, phase=phase, provenance=provenance, ranks=summaries, operators=rows,
                  sampled_steps=[step for step, _ in profile_captures(phase, workload, run.get("profile_samples"))],
                  task_details={variant: f"{variant}_tasks.csv" for variant in VARIANTS} if details else {},
                  instance_details={variant: f"{variant}_instances.csv" for variant in VARIANTS} if details else {},
                  tile_count_mismatches=tile_mismatches,
                  measurement=dict(op_span_per_call_us="sum of invocation spans / operator invocation count (us/call)",
                                   task_work_per_call_us="sum of logical task durations / operator invocation count (us/call)",
                                   invocation_envelope="first executed task start to last executed task end",
                                   task_total_ms="mean across ranks of the sum of logical task durations (ms)",
                                   op_span_ratio="TD op span per call / AscendC op span per call",
                                   task_work_ratio="TD task work per call / AscendC task work per call"),
                  complete=all(row["count_match"] for row in rows), execution_valid=execution_valid,
                  accuracy_passed=accuracy_passed)
    # Full task detail lives in CSV; keep the frequently read summary compact.
    (destination / "summary.json").write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    lines = ["# TD pipeline: AscendC vs all TD", "", *report_versions(provenance),
             f"{PROFILE_PHASES[phase]} in {'/'.join(map(str, workload))}, "
             f"{len(profile_captures(phase, workload, provenance.get('profile_samples')))} captured calls per rank/provider; "
                  f"steps={[step for step, _ in profile_captures(phase, workload, provenance.get('profile_samples'))]}.",
                  "Operator totals cover sampled calls only; no extrapolation. Accuracy and endpoint timing cover all rounds.",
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
                  f"See [accuracy.json]({'../' if phase != 'prefill' else ''}../../accuracy.json) for per-rank details."]
    (destination / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OP_PERF_REPORT] {destination / 'report.md'}", flush=True)
    if not report["complete"]:
        raise ValueError("operator invocation counts differ; see partial report")
    return report


def workload_worker(api, args, opt):
    """Delegate all model preparation, execution, timing and cleanup to pipeline."""
    rank = int(os.environ.get("RANK", 0))
    golden = opt.suite_worker == "golden"
    profile = opt.workload == "profile"
    instrumented = profile and not golden
    # Select the device profiling path before loading providers or creating the
    # observer. Golden and latency workers must ignore any inherited setting.
    os.environ["TD_GLM52_ALIGNED_PROFILE"] = "1" if instrumented else "0"
    directory = args.result_dir / f"rank_{rank}"
    directory.mkdir(parents=True, exist_ok=True)
    result = dict(exit_code=0, errors=[], instrumentation=instrumented)
    try:
        observer = None
        if not golden:
            routes = api.operator_backends(opt.variant)
            args.op_backends = json.dumps(routes)
            write_json(directory / "providers.json", routes)
            if instrumented:
                conditions = json.loads((args.case_dir / "state.json").read_text())["conditions"]
                workload = (len(conditions["tokens"]), conditions["decode_steps"], conditions["mtp_steps"])
                observer = api.profile_observer(
                    args.result_dir / "metrics" / f"rank_{rank}", opt.variant, rank, opt.ticks_per_us,
                    workload=workload,
                    captures={phase: [step for step, _ in profile_captures(phase, workload, opt.profile_samples)]
                              for phase in PROFILE_PHASES})
        api.run_worker(args, observer=observer, audit_outputs=True, reuse_exports=not golden)
        if golden and not profile:
            conditions = json.loads((args.case_dir / "state.json").read_text(encoding="utf-8"))["conditions"]
            write_json(directory / "complete.json", dict(
                decode_steps=conditions["decode_steps"], mtp_steps=conditions["mtp_steps"],
                mtp_fused_extend=conditions.get("mtp_fused_extend", False)))
    except Exception as error:
        result.update(exit_code=1, errors=[f"{type(error).__name__}: {error}"])
        details = traceback.format_exc()
        (directory / "stage-error.txt").write_text(details, encoding="utf-8")
        print(details, file=sys.stderr, flush=True)
    write_json(directory / "stage-status.json", result)
    return result["exit_code"]


def validate_golden_cache(path, request, tp_size):
    """Validate a previous Golden result before reusing its trace/outputs."""
    path = Path(path).resolve()
    state = json.loads((request / "state.json").read_text(encoding="utf-8"))
    expected_key = state["key"]
    conditions = state["conditions"]
    required = {"manifest.json", "lifecycle.json", "semantic", "performance.json", "complete.json"}
    for rank in range(tp_size):
        directory = path / f"rank_{rank}"
        if not directory.is_dir() or not required <= {item.name for item in directory.iterdir()}:
            raise ValueError(f"Golden cache is incomplete for rank {rank}: {directory}")
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("key") != expected_key or manifest.get("rank") != rank:
            raise ValueError(f"Golden cache request/rank identity differs for rank {rank}")
        value = json.loads((directory / "complete.json").read_text(encoding="utf-8"))
        if any(value.get(field, False) != conditions.get(field, False)
               for field in ("decode_steps", "mtp_steps", "mtp_fused_extend")):
            raise ValueError(f"Golden cache workload or MTP mode differs for rank {rank}")
    return path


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
    legacy_profile_golden = "profile-golden" in manifest["stages"]
    if legacy_profile_golden:
        pairs_by_kind["profile"] += (("ascendc", "golden"), ("td", "golden"))
    identity = manifest.get("identity", {})
    workloads = identity.get("workloads", {})
    operator_workload = workloads.get(
        "operator", PROFILE_WORKLOAD if legacy_profile_golden else (120, 0, 0))
    pipeline_workload = workloads.get("pipeline", PIPELINE_WORKLOAD)
    fused_workloads = {"profile": operator_workload[1] if operator_workload[2] else None,
                       "pipeline": pipeline_workload[1] if identity.get("pipeline_mtp_fused_extend") else None}
    for kind, pairs in pairs_by_kind.items():
        if not any(name.startswith(kind + "-") for name in manifest["stages"]):
            continue
        for actual, reference in pairs:
            label = f"{kind}-{actual}-vs-{reference}"
            parents = [(root / "operator-profile" / v if kind == "profile" else root / f"pipeline-{v}")
                       for v in (actual, reference)]
            ranks = []
            for rank in range(manifest.get("physical_tp_size", manifest["tp_size"])):
                if progress:
                    progress(f"accuracy:{label}:rank_{rank}", force=True)
                directories = [parent / f"rank_{rank}" for parent in parents]
                try:
                    left, right = [json.loads((d / "manifest.json").read_text(encoding="utf-8")) for d in directories]
                    if left["key"] != right["key"] or any(item["rank"] != rank for item in (left, right)):
                        raise ValueError("output manifests have different request or rank identities")
                    left_names, right_names = set(left["outputs"]), set(right["outputs"])
                    expected = {"logits", "final_hidden"}
                    if fused_workloads[kind] is not None:
                        expected = {module.mtp_names(step)[0] + name
                                    for step in range(fused_workloads[kind] + 1)
                                    for name in ("logits", "final_hidden", *module.fused_mtp_outputs)}
                    elif kind == "pipeline":
                        expected = {prefix + name for step in range(pipeline_workload[1] + 1)
                                    for prefix, phase, _ in (module.mtp_names(step),)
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
            analyze_profile(root / "operator-profile",
                            accuracy=accuracy["comparisons"].get("profile-td-vs-ascendc"),
                            workers=opt.operator_analysis_workers, details=opt.export_operator_details, progress=progress)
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
               "--operator-analysis-workers", str(opt.operator_analysis_workers),
               "--atol", str(atol), "--rtol", str(rtol)]
    if opt.export_operator_details:
        command.append("--export-operator-details")
    if opt.outperf:
        command += ["--outperf", str(opt.outperf.resolve())]
    process = None
    error = None
    phase = "starting"
    status = "failed"
    try:
        with (root / "analysis.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=os.name != "nt")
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
            if os.name != "nt":
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            else:
                process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                if os.name != "nt":
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    process.kill()
                process.wait()
            finally:
                # The analysis leader may exit before its pool workers.
                if os.name != "nt":
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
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


def pipeline_metrics(fused_mtp):
    metrics = {
        "prefill_ms": ("prefill", "Prefill ms"),
        "cached_tpot_ms": ("decode", "Cached TPOT ms"),
    }
    if fused_mtp:
        metrics["mtp_fused_extend_ms"] = ("mtp_fused_extend", "MTP fused extend ms")
    else:
        metrics["mtp_phase_ms"] = ("mtp_decode", "MTP decode phase ms")
        metrics["mtp_sequence_ms"] = ("mtp_sequence", "MTP sequence ms")
    return metrics


def pipeline_table_header(metrics, *, accuracy_column=False):
    labels = ["Provider", *(label for _, label in metrics.values())]
    alignment = ["---", *["---:"] * len(metrics)]
    if accuracy_column:
        labels.append("Accuracy")
        alignment.append("---")
    return ["| " + " | ".join([*labels, "Exit"]) + " |",
            "|" + "|".join([*alignment, "---:"]) + "|"]


def suite_report(root, module, accuracy):
    manifest = json.loads((root / "suite.json").read_text(encoding="utf-8"))
    identity = manifest.get("identity", {})
    _, decodes, steps = identity.get("workloads", {}).get("pipeline", PIPELINE_WORKLOAD)
    fused_mtp = identity.get("pipeline_mtp_fused_extend", False)
    expected = _expected_pipeline_calls(module, dict(
        decode_steps=decodes, mtp_steps=steps, mtp_fused_extend=fused_mtp))
    metrics = pipeline_metrics(fused_mtp)
    reports = {}
    serving = bool(identity.get("output_tokens"))
    if serving:
        metrics["prefill_ms"] = ("prefill", "Prefill ms")
        metrics["cached_tpot_ms"] = ("decode", "Target verify window ms")
    rows = []
    for variant in ("golden", *VARIANTS):
        directory = root / f"pipeline-{variant}"
        value = module.aggregate_performance(
            directory, manifest.get("physical_tp_size", manifest["tp_size"])
        )
        actual = {(call["step"], call["phase"]) for call in value.get("calls", [])}
        value["complete"] = value["available"] and actual == expected and len(value["calls"]) == len(expected)
        value["calls_expected"] = len(expected)
        value["host_peak_rss_scope"] = "workload_process_lifetime"
        value["setup_excludes_target_weight_loading"] = False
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
        rows.append(dict(provider=variant,
            complete=value["complete"], accuracy=value["accuracy"], comparison_valid=value["comparison_valid"],
            calls_observed=len(value.get("calls", ())), calls_expected=len(expected),
            exit_code=value["stage_status"].get("exit_code")))
    eligible = {provider: report for provider, report in reports.items() if report["comparison_valid"]}
    matched = module.matched_performance(eligible) if "golden" in eligible and len(eligible) > 1 else {}
    for row in rows:
        provider = row["provider"]
        report = reports[provider]
        report["matched_metrics"] = {
            name: matched.get(phase, {}).get(provider, {}).get("mean_ms")
            for name, (phase, _) in metrics.items()
        }
        if provider in eligible:
            report["matched_steps"] = {phase: stats["steps"] for phase, stats in matched.items()}
        row.update(report["matched_metrics"])
        row["decode_mean_ms"] = report.get("decode_all", {}).get("mean_ms")
        row["decode_mean_ms_vs_golden"] = None
    if serving:
        rounds = sorted(set(matched.get("decode", {}).get("steps", ())) &
                        set(matched.get("mtp_fused_extend", {}).get("steps", ())))
        for row in rows:
            calls = {(call["phase"], call["step"]): call for call in reports[row["provider"]].get("calls", ())}
            paired = rounds if row["provider"] in eligible else []
            accepted = sum(calls[("decode", step)].get("accepted_tokens", 0) for step in paired)
            elapsed = sum(calls[(phase, step)]["elapsed_s"]
                          for step in paired for phase in ("decode", "mtp_fused_extend"))
            row["accepted_token_ms"] = 1000 * elapsed / accepted if accepted else None
            reports[row["provider"]]["serving"] = dict(
                paired_rounds=paired, accepted_tokens=accepted,
                model_ms_per_accepted_token=row["accepted_token_ms"],
                caveat="model API calls only; excludes SGLang scheduler, sampling and HTTP overhead")
    golden = rows[0]
    for row in rows:
        ratios = {key: row[key] / golden[key]
                  if row["comparison_valid"] and golden["comparison_valid"] and row[key] is not None
                  and golden[key] is not None and golden[key] > 0 else None for key in metrics}
        row.update({f"{key}_vs_golden": ratio for key, ratio in ratios.items()})
        reports[row["provider"]]["ratios_vs_golden"] = ratios
    write_json(root / "pipeline-performance.json", reports)
    write_csv(root / "pipeline-performance.csv", rows)
    lines = ["# GLM5.2 benchmark suite", "", *report_versions(manifest),
             f"{identity.get('workloads', {}).get('pipeline', PIPELINE_WORKLOAD)[0]} input tokens, {decodes} verify rounds, {steps} MTP steps; instrumentation OFF. All three use the Golden request trace. "
             "AscendC and TD configurations use their selected RMSNorm providers.", ""]
    if "profile-td" in manifest["stages"]:
        lines.extend(("[120/3500/1500/7 task performance; 250 verify rounds](operator-profile/analysis/report.md)", ""))
    lines += pipeline_table_header(metrics, accuracy_column=True)
    for row in rows:
        values = []
        for key in metrics:
            ratio = row[f"{key}_vs_golden"]
            value = "n/a" if row[key] is None else f"{row[key]:.3f}"
            values.append(f"{value} ({ratio:.2f}×)" if ratio is not None else
                          f"{value} (diagnostic)" if row[key] is not None else value)
        label = "Golden" if row["provider"] == "golden" else row["provider"]
        lines.append(f"| {label} | " + " | ".join(values) + f" | {row['accuracy']} | {row['exit_code']} |")
    lines += pipeline_table_notes(fused_mtp=fused_mtp, accuracy_column=True, serving=serving)
    if serving:
        lines += ["", "## Accepted output throughput", "",
                  "| Provider | Model ms / accepted token |", "|---|---:|"]
        for row in rows:
            value = row["accepted_token_ms"]
            lines.append(f"| {row['provider']} | {value:.3f} |" if value is not None else f"| {row['provider']} | n/a |")
        lines += ["", f"Fixed acceptance including bonus: {identity['accept_length']}; output budget {identity['output_tokens']}.",
                  "Only jointly cached verify/extend rounds with matching KV lengths are paired. This is model time per accepted token, not HTTP/SGLang TPOT.",
                  "Prefill remains 120 tokens. After prefill, Golden packed KV records seed the same synthetic long prefix in all providers outside timing."]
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
    pipeline_path = root / "pipeline-performance.json"
    pipeline = json.loads(pipeline_path.read_text(encoding="utf-8")) if pipeline_path.is_file() else None
    lines = ["# GLM5.2 benchmark report", "", *report_timing(suite), *report_versions(suite)]
    profile_root = root / "operator-profile"
    summaries = {phase: profile_analysis_path(profile_root, phase) / "summary.json"
                 for phase in PROFILE_PHASES}
    if any(path.is_file() for path in summaries.values()):
        lines += ["## 结果 1：每次算子调用的累计 task 耗时对比", "",
                  "TD 与 AscendC 使用同一份请求。表中标注使用 AscendC 回退的算子。", ""]
    for phase, summary in summaries.items():
        if not summary.is_file():
            continue
        operator = json.loads(summary.read_text(encoding="utf-8"))
        provenance = operator.get("provenance", {})
        workload = tuple(provenance.get(key, 0) for key in ("tokens", "decode_steps", "mtp_steps"))
        lines += [f"### {PROFILE_PHASES[phase]}", "",
                  f"{'/'.join(map(str, workload))}, "
                  f"{len(profile_captures(phase, workload, provenance.get('profile_samples')))} captured calls per rank/provider; "
                  f"steps={[step for step, _ in profile_captures(phase, workload, provenance.get('profile_samples'))]}.",
                  "Operator totals cover sampled calls only; no extrapolation. Accuracy and endpoint timing cover all rounds.",
                  f"NPU model: {provenance.get('npu_model', provenance.get('hardware', 'unknown'))}; "
                  f"physical ranks/cards: {provenance.get('tp_size', 'unknown')}.",
                  "The primary metric is invocation span per op call. Task work sums logical-task durations per op call.",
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
    if pipeline is not None:
        identity = suite.get("identity", {})
        fused_mtp = identity.get("pipeline_mtp_fused_extend", False)
        metrics = pipeline_metrics(fused_mtp)
        tokens, decodes, steps = identity.get("workloads", {}).get("pipeline", PIPELINE_WORKLOAD)
        if identity.get("output_tokens"):
            metrics["prefill_ms"] = ("prefill", "Prefill ms")
            metrics["cached_tpot_ms"] = ("decode", "Target verify window ms")
        lines += ["## End-to-end pipeline", "", f"{tokens} input tokens, {decodes} verify rounds, {steps} MTP steps. Instrumentation OFF.", "",
                  *pipeline_table_header(metrics)]
        for provider in ("golden", "ascendc", "td"):
            row = pipeline.get(provider, {})
            ratios = row.get("ratios_vs_golden", {})
            matched = row.get("matched_metrics", {})
            values = []
            for key in metrics:
                value = matched.get(key)
                if value is None:
                    values.append("n/a")
                    continue
                ratio = ratios.get(key)
                values.append(f"{value:.3f} ({ratio:.2f}×)" if ratio is not None else
                              f"{value:.3f} (diagnostic)")
            label = "Golden" if provider == "golden" else provider
            exit_code = row.get("exit_code", row.get("stage_status", {}).get("exit_code", "n/a"))
            lines.append(f"| {label} | " + " | ".join(values) + f" | {exit_code} |")
        lines += pipeline_table_notes(fused_mtp=fused_mtp, serving=bool(identity.get("output_tokens")))
        if identity.get("output_tokens"):
            lines += ["", "### Serving KV workload", "",
                      f"Accepted output budget: {identity['output_tokens']}; fixed acceptance including bonus: {identity['accept_length']}; "
                      f"synthetic KV prefix: {identity['kv_prefix_tokens']}; capacity: {identity['capacity']} tokens.",
                      "Target page tables cover the fixed pool capacity; unused speculative positions are overwritten after acceptance. "
                      "Target and NextN page tables follow the configured capacity; the physical pool reserves page zero (6144-token capacity: 48 columns, 49 physical pages). Prefill remains 120 tokens; the synthetic prefix shares Golden packed KV seed records.",
                      "| Provider | Model ms / accepted output token |", "|---|---:|"]
            for provider in ("golden", "ascendc", "td"):
                value = pipeline.get(provider, {}).get("serving", {}).get("model_ms_per_accepted_token")
                lines.append(f"| {provider} | {value:.3f} |" if value is not None else f"| {provider} | n/a |")
            lines += ["", "Model time sums the same cached target verify and MTP extend rounds, divided by their accepted token count. "
                      "It excludes SGLang scheduler, acceptance/sampling and HTTP overhead; it is not a measured serving TPOT."]
        incomplete = [provider for provider in ("golden", "ascendc", "td")
                      if provider in pipeline and not pipeline[provider].get("complete", False)]
        if incomplete:
            _, decodes, steps = suite.get("identity", {}).get("workloads", {}).get("pipeline", PIPELINE_WORKLOAD)
            expected = (decodes + 1) * (1 + (1 if fused_mtp else 2) * bool(steps))
            details = ", ".join(
                f"{provider}={len(pipeline[provider].get('calls', ()))}/"
                f"{pipeline[provider].get('calls_expected', expected)}"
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
        print("[GITCODE_ISSUE_SKIPPED] requires all five successful stages, "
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
    identity = suite.get("identity", {})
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
    for rank in range(int(suite.get("physical_tp_size", suite.get("tp_size", 0)))):
        rank_dir = output / f"rank_{rank}"
        status_path = rank_dir / "stage-status.json"
        if not status_path.is_file():
            return False
        try:
            if json.loads(status_path.read_text(encoding="utf-8")).get("exit_code") != 0:
                return False
        except (OSError, ValueError):
            return False
        required = [rank_dir / "performance.json", rank_dir / "manifest.json"]
        if kind == "profile":
            required.extend(output / "metrics" / f"rank_{rank}" / filename
                            for phase in PROFILE_PHASES
                            for _, filename in profile_captures(phase, PROFILE_WORKLOAD, identity.get("profile_samples")))
            if variant == "ascendc":
                required.append(rank_dir / "mtp_request.pt")
                for step in range(PROFILE_WORKLOAD[1]):
                    required.extend((rank_dir / f"decode_{step}_request.pt",
                                     rank_dir / f"decode_{step}_mtp_request.pt"))
        if any(not path.is_file() for path in required):
            return False
    return True


def _record_stage_hash(root, suite, job, identity):
    value = dict(schema_version=1, job=job, hash=_stage_hash(identity, job), identity=identity)
    write_json(_stage_hash_path(root, job), value)
    suite.setdefault("stages", {}).setdefault(job, {})["hash"] = value["hash"]


def _expected_pipeline_calls(module, conditions):
    rounds = range(int(conditions["decode_steps"]) + 1)
    expected = {(step, "prefill" if step == 0 else "decode") for step in rounds}
    if conditions.get("mtp_fused_extend"):
        expected.update((step, "mtp_fused_extend") for step in rounds)
    elif conditions["mtp_steps"]:
        expected.update((step, module.mtp_names(step)[1]) for step in rounds)
        expected.update((step, "mtp_sequence") for step in rounds)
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
        if state["conditions"].get("output_tokens"):
            try:
                module.validate_kv_lifecycle(directory / f"rank_{rank}", state["conditions"])
            except (OSError, ValueError, KeyError, TypeError) as error:
                errors.append(f"rank {rank}: invalid KV lifecycle: {error}")
    return "; ".join(errors) if errors else None


def main(argv=None):
    global PROFILE_WORKLOAD, PIPELINE_WORKLOAD
    started_at = utc_now()
    opt, forwarded = options(sys.argv[1:] if argv is None else argv)
    if opt.analyze_only:
        path = opt.analyze_only.resolve()
        if (path / "suite.json").is_file():
            configure_root(opt.repo_root)
            module = pipeline()
            manifest = json.loads((path / "suite.json").read_text(encoding="utf-8"))
            workloads = manifest.get("identity", {}).get("workloads", {})
            PROFILE_WORKLOAD = tuple(workloads.get("operator", PROFILE_WORKLOAD))
            PIPELINE_WORKLOAD = tuple(workloads.get("pipeline", PIPELINE_WORKLOAD))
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
        analyze_profile(path, workers=opt.operator_analysis_workers, details=opt.export_operator_details)
        return 0
    configure_root(opt.repo_root)
    module = pipeline()
    parser = module.create_parser()
    parser.set_defaults(full_model=True, tokens=PROFILE_WORKLOAD[0],
                        decode_steps=PROFILE_WORKLOAD[1], mtp_steps=PROFILE_WORKLOAD[2],
                        memory_sample_seconds=0, launch_timeout=1200, op_backends=None)
    if opt.serving_workload:
        parser.set_defaults(capacity=6144, output_tokens=1500, accept_length=6, kv_prefix_tokens=3500)
    args = parser.parse_args(forwarded)
    if args.worker:
        if args.worker == "blockrt" and opt.suite_worker == "golden":
            return workload_worker(module, args, opt)
        if args.worker != "td" or opt.variant is None or opt.suite_worker != "provider" or opt.workload is None:
            raise ValueError("invalid benchmark worker configuration")
        return workload_worker(module, args, opt)
    if not args.model_path:
        parser.error("--model-path is required")
    if (args.tokens, args.decode_steps, args.mtp_steps) != PROFILE_WORKLOAD:
        parser.error("workloads are fixed to 120/3500/1500/7: 250 verify rounds of 8 rows")
    if (args.kv_prefix_tokens, args.output_tokens, args.accept_length) != (3500, 1500, 6):
        parser.error("baseline requires KV prefix=3500, accepted outputs=1500 and acceptance=6")
    if args.mtp_fused_extend is False:
        parser.error("benchmark workloads require fused MTP extend")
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
    args.mtp_fused_extend = True
    # Both operator and endpoint runs use the same verify-shaped target input.
    # The run_td.sh default is 7 MTP steps, hence an 8-row target window.
    args.verify_shaped_decode = True
    layers, _, _ = module.validate(args, checkpoint)
    latency_args = copy.copy(args)
    latency_args.tokens, latency_args.decode_steps, latency_args.mtp_steps = PIPELINE_WORKLOAD
    if opt.serving_workload:
        latency_args.output_tokens = 1500
    latency_args.verify_shaped_decode = True
    args.runtime_home = (args.runtime_home or Path(
        os.environ.get("MEGA_RUNTIME_HOME", str(ROOT.parent / "megakernel")))).resolve()
    latency_args.runtime_home = args.runtime_home
    if not opt.operator_only:
        module.validate(latency_args, checkpoint)
    golden_runtime = None if opt.operator_only else module.runtime_state(args.runtime_home)
    root = (opt.profile_root or ROOT / ".cache" / f"glm52-suite-{time.time_ns()}").resolve()
    cache = opt.compile_cache_dir.resolve() if opt.compile_cache_dir else None
    if not os.environ.get("MEGA_KERNEL_HOME"):
        raise RuntimeError("activate the prepared TD environment (MEGA_KERNEL_HOME required)")
    module.check_artifact_location(root, args.model_path, Path(os.environ["MEGA_KERNEL_HOME"]))
    if golden_runtime is not None:
        module.check_artifact_location(root, args.runtime_home)
    if cache is not None:
        protected = (args.runtime_home,) if golden_runtime is not None else ()
        module.check_artifact_location(cache, args.model_path, Path(os.environ["MEGA_KERNEL_HOME"]), *protected)
        if cache.is_relative_to(root) or root.is_relative_to(cache):
            raise ValueError("persistent compile cache and result directory must be separate")
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True).stdout.strip()
    if not revision:
        raise RuntimeError(f"cannot resolve current TD commit under {ROOT}")
    td_override = opt.td_commit or os.environ.get("TD_COMMIT")
    td_revision = _git_revision(ROOT, "TD", td_override)
    ascendc_revision = opt.ascendc_commit or os.environ.get("ASCENDC_COMMIT")
    if golden_runtime is not None:
        ascendc_revision = _git_revision(args.runtime_home, "AscendC", ascendc_revision)
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    identity = dict(current_commit=revision, td_commit=td_revision,
                    ascendc_commit=ascendc_revision, script_sha256=script_sha,
                    tp_size=args.tp_size, layers=layers,
                    output_tokens=latency_args.output_tokens, accept_length=args.accept_length,
                    kv_prefix_tokens=args.kv_prefix_tokens,
                    physical_tp_size=1 if args.disable_comm else args.tp_size,
                    disable_communication=bool(args.disable_comm),
                    checkpoint_sha256=module.file_hash(args.model_path / "config.json"),
                    capacity=args.capacity, token_id=args.token_id, hardware=args.hardware,
                    device_id=args.device_id, ticks_per_us=opt.ticks_per_us,
                    profile_samples=opt.profile_samples,
                    workloads=dict(operator=PROFILE_WORKLOAD, pipeline=PIPELINE_WORKLOAD),
                    pipeline_mtp_fused_extend=latency_args.mtp_fused_extend)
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
                     script_sha256=script_sha, tp_size=args.tp_size,
                     physical_tp_size=1 if args.disable_comm else args.tp_size,
                     layers=layers,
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
            output_tokens=settings.output_tokens, accept_length=settings.accept_length,
            kv_prefix_tokens=settings.kv_prefix_tokens,
            physical_tp_size=1 if settings.disable_comm else settings.tp_size,
            disable_communication=bool(settings.disable_comm),
            tokens=[args.token_id] * settings.tokens, capacity=args.capacity,
            decode_steps=settings.decode_steps, mtp_steps=settings.mtp_steps, scope="final", hardware=args.hardware,
            verify_shaped_decode=bool(settings.verify_shaped_decode),
            **({"mtp_fused_extend": True} if settings.mtp_fused_extend else {}))
        request = root / name / "request"
        if not ((request / "state.json").is_file() and (request / "request.pt").is_file()):
            module.prepare_request(settings, checkpoint, state, request)
        else:
            saved = json.loads((request / "state.json").read_text(encoding="utf-8"))
            if saved.get("conditions") != state:
                raise ValueError(f"saved request identity differs for {request}; remove it to restart")
        prepared[name] = request
    profile_root = root / "operator-profile"
    if not opt.pipeline_only:
        write_json(profile_root / "run.json", dict(revision=revision or None, identity=identity, tp_size=args.tp_size,
            profile_samples=opt.profile_samples,
            layers=layers, tokens=args.tokens, decode_steps=args.decode_steps, mtp_steps=args.mtp_steps,
            hardware=args.hardware, npu_model="A5/950", golden_workers=0,
            physical_tp_size=1 if args.disable_comm else args.tp_size,
            reference_provider="ascendc",
            request_sha256=module.file_hash(prepared["operator-profile"] / "request.pt")))
    with ExitStack() as resources:
        # Workers in this invocation share a complete, invocation-owned fixture.
        temporary = resources.enter_context(TemporaryDirectory(prefix=f".{root.name}-mtp-", dir=root.parent))
        args.mtp_model_path = latency_args.mtp_model_path = Path(temporary) / "mtp-checkpoint"
        module.prepare_mtp_checkpoint(args.model_path, checkpoint, args.mtp_model_path)
        golden_cache = None
        if not opt.operator_only and opt.golden_cache_dir is not None:
            golden_cache = validate_golden_cache(
                opt.golden_cache_dir, prepared["pipeline"],
                1 if args.disable_comm else args.tp_size)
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
            golden_cache = validate_golden_cache(
                suite["golden_cache"], prepared["pipeline"],
                1 if args.disable_comm else args.tp_size)
            link = root / "pipeline-golden"
            if not link.exists() and not link.is_symlink():
                os.symlink(golden_cache, link, target_is_directory=True)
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
        if job == "profile-ascendc":
            # A new reference trace invalidates the TD profile captured from the old one.
            _clear_stage(root, "profile-td")
            suite["stages"].pop("profile-td", None)
            suite["workers"].pop("profile-td", None)
        destination = root / f"worker-{job}"
        destination.mkdir(parents=True, exist_ok=True)
        case = prepared["operator-profile" if kind == "profile" else "pipeline"]
        golden = variant == "golden"
        settings = args if kind == "profile" else latency_args
        folder = root / "operator-profile" / variant if kind == "profile" else root / f"pipeline-{variant}"
        worker_args = ["--repo-root", str(ROOT), "--suite-worker", "golden" if golden else "provider",
                       "--workload", kind, "--profile-samples", str(opt.profile_samples)]
        if opt.serving_workload:
            worker_args += ["--serving-workload"]
        if not golden:
            worker_args += ["--variant", variant, "--ticks-per-us", str(opt.ticks_per_us)]
        reference = None
        if kind == "profile" and variant == "td":
            reference = profile_root / "ascendc"
        elif kind == "pipeline" and not golden:
            reference = root / "pipeline-golden"
        command = module.worker_command(
            settings, "blockrt" if golden else "td", case, folder,
            reference=reference,
            entrypoint=__file__, extra_args=worker_args)
        base_env = module.worker_environment(settings, "blockrt" if golden else "td", folder)
        instrumented = kind == "profile" and not golden
        env = dict(base_env, ENABLE_PROFILE="OFF",
            ENABLE_PROFILE_AICORE="ON" if instrumented else "OFF",
            PROFILE_FILTER_LEVEL="0",
            GLM52_TRACE_REPLAY="0", TD_PROFILE_METADATA_DIR=str(destination / "profile-metadata"))
        if not golden:
            if cache is not None:
                env["TRITON_CACHE_DIR"] = str(cache)
            env["PYTHONPATH"] = str(ROOT / "python") + os.pathsep + env.get("PYTHONPATH", "")
        stage = dict(status="running", instrumentation=instrumented)
        suite["stages"][job] = stage
        worker = dict(command=command, status="running")
        suite["workers"][job] = worker
        write_json(root / "suite.json", suite)
        print(f"[SUITE_WORKER] {job}: {shlex.join(command)}", flush=True)
        started = time.monotonic()
        try:
            status = module.run_logged(command, destination if golden else ROOT,
                env, destination / "td.log", args.timeout, args.heartbeat_seconds,
                launch_timeout=0 if golden else args.launch_timeout, verbose=args.verbose)
            worker.update(exit_code=status, status="complete" if status == 0 else "failed")
            if status:
                worker["errors"] = module.failure_details(destination / "td.log")
        except (OSError, RuntimeError, TimeoutError) as error:
            worker.update(exit_code=1, status="failed", errors=[str(error)])
        worker["wall_seconds"] = time.monotonic() - started
        ranks = []
        physical_tp = 1 if args.disable_comm else args.tp_size
        for rank in range(physical_tp):
            path = folder / f"rank_{rank}" / "stage-status.json"
            ranks.append(json.loads(path.read_text()) if path.is_file() else
                         dict(exit_code=1, errors=[f"rank {rank} did not complete this workload"]))
        code = int(any(item["exit_code"] for item in ranks) or worker["exit_code"] != 0)
        if not code and kind == "pipeline":
            performance_error = _validate_performance_stage(folder, physical_tp, module)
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
    print(f"[SUITE_DONE] complete={suite['complete']} accuracy_passed={suite['accuracy_passed']} "
          f"output={root}", flush=True)
    return code or int(suite["accuracy_passed"] is not True)


if __name__ == "__main__":
    raise SystemExit(main())
