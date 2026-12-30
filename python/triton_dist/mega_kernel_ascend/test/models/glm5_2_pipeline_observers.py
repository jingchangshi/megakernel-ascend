# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Optional GLM5.2 pipeline observers; no model execution or Session ownership.

Native Metrics ABI handling and capture labels live with the pipeline/runtime.
The standalone benchmark consumes their JSON output through PipelineAPI v1.
"""
from contextlib import ExitStack
import ctypes
from functools import wraps
import json
import os
import struct
import time
from unittest.mock import patch

CAPACITY = 10000
METRICS_BYTES = 64 + CAPACITY * 64


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8")


def install_routes(variant, changes):
    """Keep semantic call labels separate from task IDs and generated code."""
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import runtime, runtime_adapters
    provider = runtime_adapters.RuntimeProviderBuilder
    operators = tuple(runtime_adapters.ASCENDC_DEBUG_BACKENDS)

    def decorate(name, method):
        @wraps(method)
        def call(self, *args, **kwargs):
            outer = getattr(self, "_perf_call", None)
            if outer is not None:
                return method(self, *args, **kwargs)
            expected_provider = "ascendc" if name in getattr(runtime_adapters, "ASCENDC_MOE_UB", {}) else variant
            requested = self.provider_policy[name]
            actual = self.provider(name)
            if requested != variant or actual != expected_provider:
                raise RuntimeError(
                    f"{name}: expected policy {variant} and provider {expected_provider}, "
                    f"got policy {requested} and provider {actual}")
            invocation = getattr(self, "_perf_invocations", 0)
            self._perf_invocations = invocation + 1
            self._perf_call = dict(operator=name, invocation=invocation, provider=actual,
                                   requested_provider=requested)
            try:
                return method(self, *args, **kwargs)
            finally:
                self._perf_call = None
        return call

    for name in operators:
        method = getattr(provider, "make_" + name)
        replacement = decorate(name, method)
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

    changes.enter_context(patch.object(runtime.RuntimeModelBuilder, "_register_op", register))


class ProfileObserver:
    """Read the completed TD Metrics before another replay overwrites them."""

    def __init__(self, directory, variant, rank, ticks, workload, *, captures=None, target_mode=False):
        self.directory, self.variant, self.rank, self.ticks = directory, variant, rank, ticks
        self.target_mode = bool(target_mode)
        directory.mkdir(parents=True, exist_ok=False)
        self.builder = None
        self.armed = None
        self.tokens, self.decode_steps, self.mtp_steps = workload
        self.captured = set()
        self.expected = {("prefill", 0)}
        self.expected.update(("decode", step) for step in range(1, self.decode_steps + 1))
        if self.mtp_steps:
            self.expected.update(("mtp_fused_extend", step) for step in range(self.decode_steps + 1))
        if captures is not None:
            selected = {(phase, step) for phase, steps in captures.items() for step in steps}
            if not selected <= self.expected or ("prefill", 0) not in selected:
                raise ValueError("operator capture selection is outside the workload or lacks prefill")
            self.expected = selected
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

    def save(self, metadata, runtime, *, phase, step, token_count):
        address = runtime["aic_context"]
        if not address or self.builder is None:
            raise RuntimeError("missing native context or model builder")
        context = self.copy(address, 48)
        metrics = struct.unpack_from("<Q", context, 8)[0]
        flags, level = struct.unpack_from("<Ii", context, 16)
        ops, blocks, cubes, vectors, device = struct.unpack_from("<5H", context, 32)
        if not metadata.get("benchmark_profile"):
            raise RuntimeError("direct Metrics collection requires a rebuilt TD driver and device bitcode")
        # The observer reads profSts directly. The AICPU raw-file writer must be off.
        if (not metrics or flags != 0 or level != 0 or not 0 < ops < 32768
                or not 0 < blocks <= cubes or not 0 < cubes + vectors <= 128):
            raise RuntimeError("unsupported AicCtx ABI or profiling configuration")
        if metadata.get("platform") != "A5" or metadata.get("device_id") != device:
            raise RuntimeError("this collector supports the A5 Metrics layout only")
        if (runtime["device_id"], runtime["op_len"], runtime["block_dim"]) != (device, ops, blocks):
            raise RuntimeError("Session report differs from the profiled device context")
        if hasattr(self.builder, "_perf_labels") and hasattr(self.builder, "_op_table"):
            labels = {key: dict(value) for key, value in self.builder._perf_labels.items()}
            tasks = self.builder._op_table
            if set(labels) != set(range(ops)) or len(metadata["ops"]) != ops:
                raise RuntimeError("graph/task IDs changed (fusion/reordering/ABI)")
            # A full sorted mapping is built per call. Snapshot once per completed graph.
            tilings = self.builder.tiling_table()
            for op in metadata["ops"]:
                task = tasks[op["id"]]
                if op["type"] != task.extra_params["opgraph_op_name"]:
                    raise RuntimeError("native operator order differs from capture labels")
                labels[op["id"]]["tile_count"] = tilings[op["id"]].tilecnt
        elif hasattr(self.builder, "profile_labels") and self.builder.profile_labels:
            if len(metadata["ops"]) != ops:
                raise RuntimeError("graph/task IDs changed (fusion/reordering/ABI)")
            labels = {}
            for lbl in self.builder.profile_labels:
                op_id = int(lbl["op_id"])
                labels[op_id] = {
                    "operator": str(lbl["operator"]),
                    "invocation": int(lbl["invocation"]),
                    "provider": str(lbl["provider"]),
                    "requested_provider": str(lbl.get("requested_provider", lbl["provider"])),
                    "tile_count": int(lbl["tile_count"]),
                    "task_type": str(lbl.get("task_type", "")),
                }
            if set(labels) != set(range(ops)):
                raise RuntimeError("target profile_labels op IDs do not match native ops count")
        else:
            raise RuntimeError("missing operator capture labels on model builder/instance")
        if metadata["kernel_type"] != 2 or vectors != cubes * metadata["vector_companions"]:
            raise RuntimeError("operator capture requires an A5 mixed worker grid")
        active_workers = blocks * (1 + metadata["vector_companions"])
        rows, counts = [], []
        for worker in range(cubes + vectors):
            base = metrics + worker * METRICS_BYTES
            count, complete = struct.unpack("<qq", self.copy(base, 16))
            if worker >= active_workers:
                if count or complete:
                    raise RuntimeError(f"unexpected Metrics on unused worker {worker}")
                counts.append(0)
                continue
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
        call = (phase, step)
        if call not in self.expected or call in self.captured:
            raise RuntimeError(f"unexpected or repeated operator capture {call}")
        filename = "prefill.json" if phase == "prefill" else f"{phase}_{step}.json"
        write_json(self.directory / filename, dict(
            schema_version=2, variant=self.variant, rank=self.rank, tokens=self.tokens,
            decode_steps=self.decode_steps, mtp_steps=self.mtp_steps, rows_in_call=token_count,
            phase=phase, step=step, ticks_per_us=self.ticks,
            source="TD Session.runtime_report().aic_context / native Metrics",
            profile_flags=flags, profile_level=level, metadata=metadata,
            labels=labels, worker_counts=counts,
            row_format=["worker", "op", "tile", "begin_tick", "end_tick"], rows=rows))
        self.captured.add(call)
        print(f"[OP_CAPTURE] phase={phase} step={step} variant={self.variant} "
              f"rank={self.rank} tasks={len(rows)}", flush=True)

    def __enter__(self):
        self.changes = ExitStack()
        self.metadata = None
        try:
            # Benchmark workers already selected the profiling path at startup.
            # Keep the scoped fallback for standalone Pipeline API callers.
            key = "TD_GLM52_ALIGNED_PROFILE"
            if os.environ.get(key) != "1":
                if key in os.environ:
                    self.changes.callback(os.environ.__setitem__, key, os.environ[key])
                else:
                    self.changes.callback(os.environ.pop, key, None)
                os.environ[key] = "1"
            if self.target_mode:
                # Target runtime populates RuntimeInstance.profile_labels and native
                # Completion.profile_record["profile_metadata"] directly without legacy patching.
                return self

            from triton_dist.mega_kernel_ascend.models_blade import profile_metadata

            install_routes(self.variant, changes=self.changes)

            def write_metadata(metadata):
                # The sampled Metrics JSON already includes these labels.
                self.metadata = metadata

            # Session.run receives a metadata dictionary only for selected replays.
            self.changes.enter_context(patch.object(
                profile_metadata, "profiling_requested", lambda: self.armed is not None))
            self.changes.enter_context(patch.object(profile_metadata, "write_profile_metadata", write_metadata))
            return self
        except BaseException:
            self.changes.close()
            raise

    def prepare_capture(self, torch, *, phase, step):
        """Rendezvous physical ranks only before timing a selected replay."""
        if (phase, step) not in self.expected:
            return
        if self.armed is not None:
            raise RuntimeError("previous profile capture has not completed")
        self.metadata = None
        if torch.distributed.get_world_size() > 1:
            # A slower rank may still be exporting the preceding capture.
            # Do not charge that host skew to the model's first AllReduce.
            torch.npu.synchronize()
            torch.distributed.barrier()
            torch.npu.synchronize()
        self.armed = (phase, step)

    def target_complete(self, *, step, rows, builder):
        # The pipeline calls this after its completion wait and outside its
        # timer. Warm-up calls do not notify observers. Nothing is relaunched.
        if step <= self.decode_steps:
            self._complete("decode" if step else "prefill", step, rows, builder)

    def mtp_fused_extend_complete(self, *, step, rows, builder):
        self._complete("mtp_fused_extend", step, rows, builder)

    def _complete(self, phase, step, rows, builder):
        armed, self.armed = self.armed, None
        if (phase, step) not in self.expected and armed is None:
            return  # Skip Metrics D2H and JSON serialization for unselected rounds.
        if armed != (phase, step):
            raise RuntimeError("profile capture does not match the scheduled replay")
        rplan = getattr(builder, "runtime_plan", None)
        if rplan is not None and (rplan.static_fusion or rplan.fusion_groups):
            raise RuntimeError("static fusion is unsupported by the operator label map")
        if self.metadata is None:
            native_meta = getattr(builder, "last_profile_metadata", None)
            if isinstance(native_meta, dict):
                self.metadata = native_meta
        if self.metadata is None:
            raise RuntimeError("profiled replay did not publish native metadata")
        self.builder = builder
        try:
            self.save(self.metadata, builder.runtime_report(), phase=phase, step=step, token_count=rows)
        finally:
            self.builder = None

    def __exit__(self, exc_type, exc, tb):
        self.changes.__exit__(exc_type, exc, tb)
        if exc_type is None and self.captured != self.expected:
            raise RuntimeError(f"missing operator captures: {sorted(self.expected - self.captured)}")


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
