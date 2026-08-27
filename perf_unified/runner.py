# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Declarative correctness and Torch Event runner for Ascend operators."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import inspect
import json
import math
import os
import statistics
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from .operator_api import (
        InputBundle,
        LaunchPlan,
        OperatorCase,
        PrepareContext,
        RuntimeContext,
        ShmemConfig,
    )
    from .shmem_runtime import AclShmemSession, CaseResources
except ImportError:
    from operator_api import (
        InputBundle,
        LaunchPlan,
        OperatorCase,
        PrepareContext,
        RuntimeContext,
        ShmemConfig,
    )
    from shmem_runtime import AclShmemSession, CaseResources


DEFAULT_WARMUP = 5
DEFAULT_ITERATIONS = 50
DEFAULT_SEED = 42
DEFAULT_RTOL = 1e-3
DEFAULT_ATOL = 1e-3
_MAX_ERROR_LENGTH = 4000


@dataclass(frozen=True)
class TimingStats:
    minimum: float
    maximum: float
    median: float
    average: float
    count: int

    @classmethod
    def from_values(cls, values: Sequence[float]) -> "TimingStats":
        numbers = [float(value) for value in values]
        if not numbers:
            raise ValueError("cannot calculate timing statistics without samples")
        return cls(
            minimum=min(numbers),
            maximum=max(numbers),
            median=float(statistics.median(numbers)),
            average=sum(numbers) / len(numbers),
            count=len(numbers),
        )


@dataclass(frozen=True)
class EventMeasurement:
    golden_samples_us: Tuple[float, ...]
    custom_samples_us: Tuple[float, ...]


@dataclass
class CaseRunResult:
    case_index: int
    case: OperatorCase
    correctness_status: str
    performance_status: str = "pending"
    failed_ranks: Tuple[int, ...] = ()
    error: str = ""
    golden_stats: Optional[TimingStats] = None
    custom_stats: Optional[TimingStats] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OperatorReport:
    operator_name: str
    card_count: int
    results: Tuple[CaseRunResult, ...]


@dataclass(frozen=True)
class OperatorDefinition:
    name: str
    module: ModuleType
    golden: Callable[..., Any]
    custom_op: Optional[Callable[..., Any]]


@dataclass
class _BoundCase:
    golden_call: Callable[[], Any]
    custom_call: Callable[[], Any]
    before_golden: Optional[Callable[[], Any]] = None
    before_custom: Optional[Callable[[], Any]] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    cleanup: Optional[Callable[[], Any]] = None


def _case_description(result: CaseRunResult) -> str:
    shapes = json.dumps(result.case.input_shapes, separators=(",", ":"))
    labels = json.dumps(
        dict(result.case.labels), sort_keys=True, separators=(",", ":"), default=str
    )
    return f"case={result.case_index} shapes={shapes} labels={labels}"


def _print_correctness_progress(result: CaseRunResult) -> None:
    status = "PASS" if result.correctness_status == "passed" else "FAIL"
    message = f"[{status}] phase=correctness {_case_description(result)}"
    if result.error:
        message += f" error={result.error}"
    print(message, flush=True)


def _print_performance_progress(result: CaseRunResult) -> None:
    if result.performance_status != "completed":
        error = f" error={result.error}" if result.error else ""
        print(
            f"[FAIL] phase=performance {_case_description(result)} "
            f"status={result.performance_status}{error}",
            flush=True,
        )
        return
    assert result.golden_stats is not None and result.custom_stats is not None
    speedup = _ratio(result.golden_stats.average, result.custom_stats.average)
    print(
        f"[PASS] phase=performance {_case_description(result)} "
        f"golden_avg_us={result.golden_stats.average:.3f} "
        f"custom_avg_us={result.custom_stats.average:.3f} speedup={speedup:.4f}x",
        flush=True,
    )


class TorchEventTimer:
    """Measure paired NPU calls and reduce corresponding samples by rank MAX."""

    def __init__(
        self,
        warmup: int,
        iterations: int,
        runtime: Optional[RuntimeContext] = None,
        *,
        barrier: Optional[Callable[[], Any]] = None,
        synchronize: Optional[Callable[[], Any]] = None,
        event_factory: Optional[Callable[[], Any]] = None,
        rank_max: Optional[Callable[[Sequence[float]], Sequence[float]]] = None,
    ) -> None:
        if warmup < 0 or iterations <= 0:
            raise ValueError("warmup must be non-negative and iterations positive")
        self.warmup = warmup
        self.iterations = iterations
        self.runtime = runtime
        self._barrier = barrier
        self._synchronize = synchronize
        self._event_factory = event_factory
        self._rank_max = rank_max

    def _load_runtime(self) -> None:
        if (
            self._barrier is not None
            and self._synchronize is not None
            and self._event_factory is not None
            and self._rank_max is not None
        ):
            return
        if self.runtime is None:
            raise RuntimeError("TorchEventTimer requires a RuntimeContext")
        torch = self.runtime.torch
        dist = self.runtime.dist
        if self._barrier is None:
            self._barrier = self.runtime.barrier
        if self._synchronize is None:
            self._synchronize = self.runtime.synchronize
        if self._event_factory is None:
            self._event_factory = lambda: torch.npu.Event(enable_timing=True)
        if self._rank_max is None:

            def reduce_max(samples: Sequence[float]) -> Sequence[float]:
                tensor = torch.tensor(
                    list(samples), dtype=torch.float32, device=self.runtime.device
                )
                dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
                return [float(value) for value in tensor.cpu().tolist()]

            self._rank_max = reduce_max

    def _run_one(
        self,
        callback: Callable[[], Any],
        before: Optional[Callable[[], Any]],
        *,
        measured: bool,
    ) -> float:
        assert self._barrier is not None
        assert self._synchronize is not None
        assert self._event_factory is not None
        self._barrier()
        if before is not None:
            before()
            self._synchronize()
            self._barrier()
        if not measured:
            callback()
            self._synchronize()
            self._barrier()
            return 0.0
        start_event, end_event = self._event_factory(), self._event_factory()

        start_event.record()
        callback()
        end_event.record()
        end_event.synchronize()
        elapsed_us = float(start_event.elapsed_time(end_event)) * 1000.0
        self._barrier()
        return float(elapsed_us)

    def measure_pair(
        self,
        golden_call: Callable[[], Any],
        custom_call: Callable[[], Any],
        *,
        before_golden: Optional[Callable[[], Any]] = None,
        before_custom: Optional[Callable[[], Any]] = None,
    ) -> EventMeasurement:
        self._load_runtime()
        calls = {
            "golden": (golden_call, before_golden),
            "custom": (custom_call, before_custom),
        }
        local: Dict[str, List[float]] = {"golden": [], "custom": []}

        # Match the standalone operator benchmark: warm up and measure the
        # Golden path completely before starting the Triton path.
        def run_phase(name: str) -> None:
            for _ in range(self.warmup):
                _ = self._run_one(*calls[name], measured=False)
            for _ in range(self.iterations):
                local[name].append(
                    self._run_one(*calls[name], measured=True)
                )

        run_phase("golden")
        run_phase("custom")
        assert self._rank_max is not None
        return EventMeasurement(
            golden_samples_us=tuple(float(value) for value in self._rank_max(local["golden"])),
            custom_samples_us=tuple(float(value) for value in self._rank_max(local["custom"])),
        )


def load_operator(operator_path: str) -> OperatorDefinition:
    """Load and validate one declarative operator module by file path."""

    path = Path(operator_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"operator file does not exist: {path}")
    path_digest = hashlib.sha256(str(path).encode("utf-8")).hexdigest()[:12]
    module_name = f"_perf_unified_{path.stem}_{path_digest}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot create an import spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    parent = str(path.parent)
    parent_added = parent not in sys.path
    if parent_added:
        sys.path.append(parent)
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(module_name, None)
        raise
    finally:
        if parent_added:
            sys.path.remove(parent)

    golden = getattr(module, "golden", None)
    custom_op = getattr(module, "custom_op", None)
    build_plan = getattr(module, "build_plan", None)
    if not callable(golden):
        raise ValueError(f"{path}: required export golden must be callable")
    if custom_op is not None and not callable(custom_op):
        raise ValueError(f"{path}: optional export custom_op must be callable")
    if not any(callable(value) for value in (custom_op, build_plan)):
        raise ValueError(
            f"{path}: define callable custom_op or build_plan(context)"
        )
    if not any(
        (
            hasattr(module, "CASES"),
            hasattr(module, "INPUT_SHAPES"),
            callable(getattr(module, "make_cases", None)),
        )
    ):
        raise ValueError(
            f"{path}: define CASES, INPUT_SHAPES, or callable make_cases(runtime)"
        )
    for name in (
        "input_factory",
        "make_cases",
        "build_plan",
    ):
        value = getattr(module, name, None)
        if value is not None and not callable(value):
            raise ValueError(f"{path}: optional export {name} must be callable")
    shmem_config = getattr(module, "SHMEM", None)
    if shmem_config is not None and not isinstance(shmem_config, ShmemConfig):
        try:
            shmem_config = ShmemConfig(
                engine=shmem_config.engine,
                local_mem_size=shmem_config.local_mem_size,
                tls_enabled=getattr(shmem_config, "tls_enabled", False),
                tls_path=getattr(shmem_config, "tls_path", ""),
            )
        except (AttributeError, TypeError, ValueError) as error:
            raise ValueError(
                f"{path}: SHMEM must be operator_api.ShmemConfig"
            ) from error
        setattr(module, "SHMEM", shmem_config)
    return OperatorDefinition(
        name=str(getattr(module, "OPERATOR_NAME", path.stem)),
        module=module,
        golden=golden,
        custom_op=custom_op,
    )


def _normalize_shape(raw_shape: Any, context: str) -> Tuple[int, ...]:
    if not isinstance(raw_shape, (list, tuple)):
        raise ValueError(f"{context}: shape must be a list or tuple of integers")
    shape = tuple(raw_shape)
    if any(not isinstance(value, int) or isinstance(value, bool) or value < 0 for value in shape):
        raise ValueError(f"{context}: shape dimensions must be non-negative integers")
    return shape


def _normalize_case(raw_case: Any, case_index: int) -> OperatorCase:
    if isinstance(raw_case, OperatorCase) or hasattr(raw_case, "input_shapes"):
        raw_shapes = raw_case.input_shapes
        labels = dict(getattr(raw_case, "labels", {}))
    else:
        raw_shapes = raw_case
        labels = {}
    if not isinstance(raw_shapes, (list, tuple)) or not raw_shapes:
        raise ValueError(f"case {case_index}: expected a non-empty list of input shapes")
    shapes = tuple(
        _normalize_shape(shape, f"case {case_index} input {input_index}")
        for input_index, shape in enumerate(raw_shapes)
    )
    return OperatorCase(shapes, labels)


def build_cases(
    definition: OperatorDefinition,
    runtime: RuntimeContext,
) -> Tuple[OperatorCase, ...]:
    declared = getattr(definition.module, "CASES", None)
    factory = getattr(definition.module, "make_cases", None)
    if declared is not None:
        raw_cases = declared
    elif callable(factory):
        raw_cases = factory(runtime)
    else:
        raw_cases = getattr(definition.module, "INPUT_SHAPES")
    if isinstance(raw_cases, (str, bytes)) or not isinstance(raw_cases, Sequence):
        raise ValueError("CASES/INPUT_SHAPES/make_cases must produce a sequence of cases")
    cases = tuple(_normalize_case(raw_case, index) for index, raw_case in enumerate(raw_cases))
    if not cases:
        raise ValueError("operator produced no input cases")
    return cases


def _case_seed(case_index: int, runtime: RuntimeContext) -> int:
    return DEFAULT_SEED + case_index * runtime.world_size + runtime.rank


def create_inputs(
    definition: OperatorDefinition,
    case: OperatorCase,
    case_index: int,
    runtime: RuntimeContext,
) -> InputBundle:
    seed = _case_seed(case_index, runtime)
    torch = runtime.torch
    torch.manual_seed(seed)
    if hasattr(torch.npu, "manual_seed"):
        torch.npu.manual_seed(seed)
    factory = getattr(definition.module, "input_factory", None)
    if callable(factory):
        inputs = factory(case, runtime)
        if isinstance(inputs, InputBundle) or hasattr(inputs, "args"):
            return InputBundle(
                tuple(inputs.args),
                dict(getattr(inputs, "kwargs", {})),
            )
        if isinstance(inputs, (list, tuple)):
            return InputBundle(tuple(inputs))
        raise TypeError("input_factory must return InputBundle, tuple, or list")
    dtype = getattr(definition.module, "DTYPE", torch.bfloat16)
    args = tuple(
        torch.randn(shape, dtype=dtype, device=runtime.device) for shape in case.input_shapes
    )
    return InputBundle(args)


def _validate_plain_call(
    name: str,
    callback: Callable[..., Any],
    inputs: InputBundle,
) -> None:
    try:
        inspect.signature(callback).bind(*inputs.args, **inputs.kwargs)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} cannot accept generated inputs: {error}") from error


def _normalize_launch_plan(raw: Any) -> LaunchPlan:
    if isinstance(raw, LaunchPlan):
        return raw
    try:
        return LaunchPlan(
            launch=raw.launch,
            outputs=raw.outputs,
            before_golden=getattr(raw, "before_golden", None),
            before_custom=getattr(raw, "before_custom", None),
            metadata=dict(getattr(raw, "metadata", {})),
            cleanup=getattr(raw, "cleanup", None),
        )
    except AttributeError as error:
        raise TypeError("build_plan must return operator_api.LaunchPlan") from error


def _bind_case(
    definition: OperatorDefinition,
    case: OperatorCase,
    case_index: int,
    runtime: RuntimeContext,
    shmem_session: Optional[Any] = None,
) -> _BoundCase:
    inputs = create_inputs(definition, case, case_index, runtime)
    build_plan = getattr(definition.module, "build_plan", None)
    if callable(build_plan):
        resources = CaseResources(shmem_session)
        context = PrepareContext(
            case=case,
            inputs=inputs,
            runtime=runtime,
            resources=resources,
        )
        try:
            _validate_plain_call("golden", definition.golden, inputs)
            plan = _normalize_launch_plan(build_plan(context))
            if not callable(plan.launch):
                raise TypeError("LaunchPlan.launch must be callable")
            if plan.cleanup is not None:
                resources.defer(plan.cleanup)
        except Exception as error:
            try:
                resources.close()
            except Exception as cleanup_error:
                raise RuntimeError(
                    f"build_plan failed with {type(error).__name__}: {error}; "
                    f"resource cleanup also failed: {cleanup_error}"
                ) from error
            raise

        def custom_call() -> Any:
            plan.launch()
            return plan.outputs

        return _BoundCase(
            golden_call=lambda: definition.golden(*inputs.args, **inputs.kwargs),
            custom_call=custom_call,
            before_golden=plan.before_golden,
            before_custom=plan.before_custom,
            metadata=dict(plan.metadata),
            cleanup=resources.close,
        )
    if definition.custom_op is None:
        raise RuntimeError("operator does not provide a callable custom_op")
    _validate_plain_call("golden", definition.golden, inputs)
    _validate_plain_call("custom_op", definition.custom_op, inputs)
    return _BoundCase(
        golden_call=lambda: definition.golden(*inputs.args, **inputs.kwargs),
        custom_call=lambda: definition.custom_op(*inputs.args, **inputs.kwargs),
    )


def _error_text(error: BaseException) -> str:
    text = f"{type(error).__name__}: {error}"
    return text if len(text) <= _MAX_ERROR_LENGTH else text[: _MAX_ERROR_LENGTH - 3] + "..."


def _run_synchronized(
    runtime: RuntimeContext, callback: Callable[[], Any]
) -> Tuple[Any, Tuple[str, ...]]:
    runtime.barrier()
    result = None
    error = ""
    try:
        result = callback()
    except Exception as caught:  # Keep every rank in the same control flow.
        error = _error_text(caught)
    finally:
        try:
            runtime.synchronize()
        except Exception as caught:
            if not error:
                error = _error_text(caught)
        runtime.barrier()
    return result, runtime.gather_strings(error)


def _run_bound_call(
    runtime: RuntimeContext,
    callback: Callable[[], Any],
    before: Optional[Callable[[], Any]],
) -> Tuple[Any, Tuple[str, ...], Tuple[str, ...]]:
    before_errors: Tuple[str, ...] = ("",) * runtime.world_size
    if before is not None:
        _, before_errors = _run_synchronized(runtime, before)
    if any(before_errors):
        return None, before_errors, ("",) * runtime.world_size
    result, call_errors = _run_synchronized(runtime, callback)
    return result, before_errors, call_errors


def _assert_outputs_close(
    torch: Any,
    actual: Any,
    expected: Any,
    *,
    path: str = "output",
) -> None:
    actual_tensor = bool(torch.is_tensor(actual))
    expected_tensor = bool(torch.is_tensor(expected))
    if actual_tensor or expected_tensor:
        if not (actual_tensor and expected_tensor):
            raise AssertionError(f"{path}: golden/custom tensor structure differs")
        torch.testing.assert_close(
            actual,
            expected,
            rtol=DEFAULT_RTOL,
            atol=DEFAULT_ATOL,
        )
        return
    if isinstance(expected, Mapping):
        if not isinstance(actual, Mapping) or set(actual) != set(expected):
            raise AssertionError(f"{path}: golden/custom mapping keys differ")
        for key in expected:
            _assert_outputs_close(
                torch,
                actual[key],
                expected[key],
                path=f"{path}[{key!r}]",
            )
        return
    if isinstance(expected, (tuple, list)):
        if type(actual) is not type(expected) or len(actual) != len(expected):
            raise AssertionError(f"{path}: golden/custom sequence structure differs")
        for index, (actual_item, expected_item) in enumerate(zip(actual, expected)):
            _assert_outputs_close(
                torch,
                actual_item,
                expected_item,
                path=f"{path}[{index}]",
            )
        return
    if actual != expected:
        raise AssertionError(f"{path}: custom value {actual!r} != golden value {expected!r}")


def _append_rank_errors(
    messages: List[List[str]], stage: str, errors: Sequence[str]
) -> None:
    for rank, error in enumerate(errors):
        if error:
            messages[rank].append(f"{stage}: {error}")


def _cleanup_partial_bound(
    runtime: RuntimeContext, prepared: Any
) -> Tuple[str, ...]:
    cleanup = prepared.cleanup if isinstance(prepared, _BoundCase) else None
    _, errors = _run_synchronized(
        runtime,
        lambda: cleanup() if cleanup is not None else None,
    )
    return errors


def run_correctness_case(
    definition: OperatorDefinition,
    case: OperatorCase,
    case_index: int,
    runtime: RuntimeContext,
    shmem_session: Optional[Any] = None,
) -> CaseRunResult:
    messages: List[List[str]] = [[] for _ in range(runtime.world_size)]
    prepared: Optional[_BoundCase] = None
    prepared_value, prepare_errors = _run_synchronized(
        runtime,
        lambda: _bind_case(
            definition,
            case,
            case_index,
            runtime,
            shmem_session,
        ),
    )
    _append_rank_errors(messages, "prepare", prepare_errors)
    if any(prepare_errors):
        cleanup_errors = _cleanup_partial_bound(runtime, prepared_value)
        _append_rank_errors(messages, "cleanup_after_prepare_failure", cleanup_errors)
    else:
        prepared = prepared_value
        golden_result, before_golden_errors, golden_errors = _run_bound_call(
            runtime, prepared.golden_call, prepared.before_golden
        )
        _append_rank_errors(messages, "before_golden", before_golden_errors)
        _append_rank_errors(messages, "golden", golden_errors)
        custom_result, before_custom_errors, custom_errors = _run_bound_call(
            runtime, prepared.custom_call, prepared.before_custom
        )
        _append_rank_errors(messages, "before_custom", before_custom_errors)
        _append_rank_errors(messages, "custom", custom_errors)
        if not any(
            before_golden_errors
            + golden_errors
            + before_custom_errors
            + custom_errors
        ):
            _, compare_errors = _run_synchronized(
                runtime,
                lambda: _assert_outputs_close(
                    runtime.torch,
                    custom_result,
                    golden_result,
                ),
            )
            _append_rank_errors(messages, "compare", compare_errors)
        if prepared.cleanup is not None:
            _, cleanup_errors = _run_synchronized(runtime, prepared.cleanup)
            _append_rank_errors(messages, "cleanup", cleanup_errors)

    failed_ranks = tuple(rank for rank, errors in enumerate(messages) if errors)
    error = " | ".join(
        f"rank {rank}: {'; '.join(messages[rank])}" for rank in failed_ranks
    )
    return CaseRunResult(
        case_index=case_index,
        case=case,
        correctness_status="failed" if failed_ranks else "passed",
        failed_ranks=failed_ranks,
        error=error,
        metadata=dict(prepared.metadata) if prepared is not None else {},
    )


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0.0 else 0.0


def _make_report(
    definition: OperatorDefinition,
    runtime: RuntimeContext,
    results: Sequence[CaseRunResult],
) -> OperatorReport:
    return OperatorReport(
        operator_name=definition.name,
        card_count=runtime.world_size,
        results=tuple(results),
    )


def run_operator(
    definition: OperatorDefinition,
    runtime: RuntimeContext,
    output_path: str,
    *,
    correctness_only: bool = False,
    timer_factory: Optional[Callable[[RuntimeContext], Any]] = None,
    shmem_session_factory: Optional[
        Callable[[RuntimeContext, ShmemConfig], Any]
    ] = None,
) -> Tuple[OperatorReport, int]:
    """Run all correctness cases and optionally measure performance."""

    cases_value, case_errors = _run_synchronized(
        runtime, lambda: build_cases(definition, runtime)
    )
    if any(case_errors):
        details = "; ".join(
            f"rank {rank}: {error}"
            for rank, error in enumerate(case_errors)
            if error
        )
        raise RuntimeError(f"operator case construction failed: {details}")
    cases: Tuple[OperatorCase, ...] = cases_value
    case_signature = json.dumps(
        [
            {
                "input_shapes": case.input_shapes,
                "labels": dict(case.labels),
            }
            for case in cases
        ],
        sort_keys=True,
        default=str,
    )
    signatures = runtime.gather_strings(case_signature)
    if len(set(signatures)) != 1:
        raise ValueError("operator cases must be identical and ordered equally on every rank")

    shmem_config = getattr(definition.module, "SHMEM", None)
    shmem_session = None
    if shmem_config is not None:
        session_factory = shmem_session_factory or AclShmemSession
        shmem_session, session_errors = _run_synchronized(
            runtime,
            lambda: session_factory(runtime, shmem_config),
        )
        if any(session_errors):
            details = "; ".join(
                f"rank {rank}: {error}"
                for rank, error in enumerate(session_errors)
                if error
            )
            raise RuntimeError(f"aclshmem session creation failed: {details}")
        _, init_errors = _run_synchronized(runtime, shmem_session.initialize)
        if any(init_errors):
            _, finalize_errors = _run_synchronized(runtime, shmem_session.finalize)
            combined_errors = tuple(
                (
                    f"{init_error}; finalize after partial init: {finalize_error}"
                    if init_error and finalize_error
                    else init_error or finalize_error
                )
                for init_error, finalize_error in zip(init_errors, finalize_errors)
            )
            details = "; ".join(
                f"rank {rank}: {error}"
                for rank, error in enumerate(combined_errors)
                if error
            )
            raise RuntimeError(f"aclshmem initialization failed: {details}")

    report: Optional[OperatorReport] = None
    exit_code = 0
    try:
        results = []
        for index, case in enumerate(cases):
            result = run_correctness_case(
                definition,
                case,
                index,
                runtime,
                shmem_session,
            )
            results.append(result)
            if runtime.rank == 0:
                _print_correctness_progress(result)
        if any(result.correctness_status == "failed" for result in results):
            for result in results:
                result.performance_status = "blocked_by_correctness_failure"
            report = _make_report(definition, runtime, results)
            exit_code = 1
        elif correctness_only:
            for result in results:
                result.performance_status = "skipped_by_request"
            report = _make_report(definition, runtime, results)
        else:
            timer, timer_errors = _run_synchronized(
                runtime,
                lambda: (
                    timer_factory(runtime)
                    if timer_factory is not None
                    else TorchEventTimer(
                        DEFAULT_WARMUP, DEFAULT_ITERATIONS, runtime
                    )
                ),
            )
            if any(timer_errors):
                details = "; ".join(
                    f"rank {rank}: {error}"
                    for rank, error in enumerate(timer_errors)
                    if error
                )
                raise RuntimeError(
                    f"performance timer initialization failed: {details}"
                )
            for result, case in zip(results, cases):
                try:
                    prepared_value, prepare_errors = _run_synchronized(
                        runtime,
                        lambda case=case, index=result.case_index: _bind_case(
                            definition,
                            case,
                            index,
                            runtime,
                            shmem_session,
                        ),
                    )
                    if any(prepare_errors):
                        cleanup_errors = _cleanup_partial_bound(
                            runtime, prepared_value
                        )
                        details = "; ".join(
                            f"rank {rank}: {error}"
                            for rank, error in enumerate(prepare_errors)
                            if error
                        )
                        cleanup_details = "; ".join(
                            f"rank {rank}: {error}"
                            for rank, error in enumerate(cleanup_errors)
                            if error
                        )
                        if cleanup_details:
                            details += (
                                f"; cleanup after partial prepare: {cleanup_details}"
                            )
                        raise RuntimeError(
                            f"performance prepare failed for case "
                            f"{result.case_index}: {details}"
                        )
                    prepared: _BoundCase = prepared_value
                    try:
                        measurement = timer.measure_pair(
                            prepared.golden_call,
                            prepared.custom_call,
                            before_golden=prepared.before_golden,
                            before_custom=prepared.before_custom,
                        )
                        result.golden_stats = TimingStats.from_values(
                            measurement.golden_samples_us
                        )
                        result.custom_stats = TimingStats.from_values(
                            measurement.custom_samples_us
                        )
                        result.performance_status = "completed"
                        result.metadata = dict(prepared.metadata)
                    finally:
                        if prepared.cleanup is not None:
                            _, cleanup_errors = _run_synchronized(
                                runtime, prepared.cleanup
                            )
                            if any(cleanup_errors):
                                details = "; ".join(
                                    f"rank {rank}: {error}"
                                    for rank, error in enumerate(cleanup_errors)
                                    if error
                                )
                                raise RuntimeError(
                                    f"performance cleanup failed for case "
                                    f"{result.case_index}: {details}"
                                )
                except Exception as error:
                    result.performance_status = "failed"
                    result.error = str(error)
                    if runtime.rank == 0:
                        _print_performance_progress(result)
                    raise
                if runtime.rank == 0:
                    _print_performance_progress(result)
            report = _make_report(definition, runtime, results)
    finally:
        if shmem_session is not None:
            _, finalize_errors = _run_synchronized(
                runtime, shmem_session.finalize
            )
            if any(finalize_errors):
                details = "; ".join(
                    f"rank {rank}: {error}"
                    for rank, error in enumerate(finalize_errors)
                    if error
                )
                raise RuntimeError(f"aclshmem finalization failed: {details}")

    assert report is not None
    _, report_errors = _run_synchronized(
        runtime,
        lambda: (
            (write_report(report, output_path), print_report(report, include_cases=False))
            if runtime.rank == 0
            else None
        ),
    )
    if any(report_errors):
        details = "; ".join(
            f"rank {rank}: {error}"
            for rank, error in enumerate(report_errors)
            if error
        )
        raise RuntimeError(f"failed to write operator report: {details}")
    return report, exit_code


def _timing_values(stats: Optional[TimingStats], prefix: str) -> Dict[str, Any]:
    if stats is None:
        return {
            f"{prefix}_min_us": "",
            f"{prefix}_max_us": "",
            f"{prefix}_median_us": "",
            f"{prefix}_average_us": "",
        }
    return {
        f"{prefix}_min_us": stats.minimum,
        f"{prefix}_max_us": stats.maximum,
        f"{prefix}_median_us": stats.median,
        f"{prefix}_average_us": stats.average,
    }


def write_report(report: OperatorReport, output_path: str) -> None:
    output = Path(output_path).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    label_fields: List[str] = []
    for result in report.results:
        for label in result.case.labels:
            if label not in label_fields:
                label_fields.append(label)
    timing_fields = [
        "golden_min_us",
        "golden_max_us",
        "golden_median_us",
        "golden_average_us",
        "custom_min_us",
        "custom_max_us",
        "custom_median_us",
        "custom_average_us",
        "speedup_min",
        "speedup_max",
        "speedup_median",
        "speedup_average",
    ]
    conflicts = set(label_fields) & set(timing_fields)
    if conflicts:
        raise ValueError(
            "case labels conflict with CSV performance fields: "
            f"{', '.join(sorted(conflicts))}"
        )
    fields = label_fields + timing_fields
    rows = []
    for result in report.results:
        if (
            result.correctness_status != "passed"
            or result.performance_status != "completed"
        ):
            continue
        golden = result.golden_stats
        custom = result.custom_stats
        assert golden is not None and custom is not None
        row: Dict[str, Any] = dict(result.case.labels)
        row.update(
            {
                "speedup_min": _ratio(golden.minimum, custom.minimum),
                "speedup_max": _ratio(golden.maximum, custom.maximum),
                "speedup_median": _ratio(golden.median, custom.median),
                "speedup_average": _ratio(golden.average, custom.average),
            }
        )
        row.update(_timing_values(golden, "golden"))
        row.update(_timing_values(custom, "custom"))
        rows.append(row)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[INFO] wrote {output}")


def print_report(report: OperatorReport, *, include_cases: bool = True) -> None:
    failed = [result for result in report.results if result.correctness_status == "failed"]
    print(
        f"OPERATOR={report.operator_name} CARDS={report.card_count} "
        f"CASES={len(report.results)} CORRECTNESS_FAILED={len(failed)}"
    )
    if include_cases:
        for result in report.results:
            if result.correctness_status == "failed":
                print(f"case={result.case_index} correctness=FAILED {result.error}")
            elif result.performance_status == "completed":
                assert result.golden_stats is not None and result.custom_stats is not None
                speedup = _ratio(result.golden_stats.average, result.custom_stats.average)
                print(
                    f"case={result.case_index} correctness=PASSED "
                    f"golden_avg_us={result.golden_stats.average:.3f} "
                    f"custom_avg_us={result.custom_stats.average:.3f} "
                    f"speedup={speedup:.4f}x"
                )
            else:
                print(
                    f"case={result.case_index} correctness=PASSED "
                    "performance=BLOCKED"
                )
    if failed:
        print("SUMMARY performance skipped because one or more correctness cases failed")
    elif all(
        result.performance_status == "skipped_by_request"
        for result in report.results
    ):
        print(
            f"SUMMARY correctness-only cases={len(report.results)} "
            "performance skipped by request"
        )
    else:
        speedups = [
            _ratio(result.golden_stats.average, result.custom_stats.average)
            for result in report.results
            if result.golden_stats is not None and result.custom_stats is not None
        ]
        geometric = math.exp(
            sum(math.log(max(value, 1e-12)) for value in speedups) / len(speedups)
        )
        print(
            f"SUMMARY cases={len(speedups)} average_speedup={statistics.fmean(speedups):.4f}x "
            f"geometric_mean_speedup={geometric:.4f}x"
        )


def initialize_runtime() -> Tuple[RuntimeContext, bool]:
    try:
        import torch
        import torch_npu  # noqa: F401
        import torch.distributed as dist
    except ImportError as error:
        raise RuntimeError("runner requires torch, torch_npu, and torch.distributed") from error
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    owns_process_group = not dist.is_initialized()
    if owns_process_group:
        dist.init_process_group(backend="hccl")
    runtime = RuntimeContext(
        rank=dist.get_rank(),
        world_size=dist.get_world_size(),
        local_rank=local_rank,
        device=torch.device(f"npu:{local_rank}"),
        torch=torch,
        dist=dist,
    )
    return runtime, owns_process_group


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Worker for declarative Ascend correctness and Torch Event tests"
    )
    parser.add_argument("operator_file")
    parser.add_argument("--output", required=True)
    parser.add_argument("--expected-world-size", type=int, required=True)
    parser.add_argument("--correctness-only", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)

    runtime, owns_process_group = initialize_runtime()
    try:
        if runtime.world_size != args.expected_world_size:
            raise ValueError(
                f"launcher requested {args.expected_world_size} cards, "
                f"but distributed world size is {runtime.world_size}"
            )
        definition = load_operator(args.operator_file)
        _, exit_code = run_operator(
            definition,
            runtime,
            args.output,
            correctness_only=args.correctness_only,
        )
        return exit_code
    finally:
        if owns_process_group:
            runtime.dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
