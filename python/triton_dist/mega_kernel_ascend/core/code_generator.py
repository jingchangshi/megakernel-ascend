# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel source generator.
#
# Only generates source string; exec is done by ModelBuilder.
# Dispatch selects op_id (Graph node index) and calls named compute fns.
# Compute calls come from the op's own ``codegen_<op>`` (see
# ``models_blade/tasks``); completion drains the local pipelines.
from __future__ import annotations

import textwrap
import os
from string import Template
from typing import Dict, List, Mapping, Union

from .registry import registry
from .task_base import OpTask
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..models_blade.exports import PrebuiltCall

# op_id (Graph node index) -> OpTask, the blade counterpart of the task list
# ``mega_triton_kernel.core.code_generator.generate_code`` walks.
OpTable = Mapping[int, OpTask]

_DISPATCH_PLACEHOLDER = "$DISPATCH_CODE"
_FUSION_BINDINGS_PLACEHOLDER = "{fusion_bindings}"

TASK_SYNC_DEP_COUNT_SHIFT = 4
TASK_SYNC_DEP_COUNT_MASK = 0x3FF
TASK_SYNC_NEXT_SKIP_MASK = 1 << 15

def aicore_profile_enabled() -> bool:
    return os.getenv("ENABLE_PROFILE_AICORE", "").lower() in ("1", "on", "true")


def pre_dispatch_enabled() -> bool:
    return os.getenv("ENABLE_PRE_DISPATCH", "").lower() in ("1", "on", "true")


_MEGA_KERNEL_TEMPLATE = Template("""
import triton
import triton_dist
import triton.language as tl
import triton_dist.language as dl$DEVICE_IMPORTS
from triton_dist.mega_kernel_ascend.kernels.task_context_blade import (
    Context, Scoreboard, global_block_idx_mix,
    global_block_idx, query_ts_condition, wait_ts_ready,
    STAGE_START, STAGE_AICPU_HS, STAGE_READY, STAGE_START_LOOP,
    STAGE_QUIT, STAGE_QUIT_ACK,
    QUIT_OPCODE, TASK_RING_SIZE,
    COND_STEP_COMPLETION_ONLY, COND_STEP_PRE_NOTIFY_AND_COMPLETION,
)
from triton_dist.mega_kernel_ascend.kernels import *
from triton_dist.mega_kernel_ascend.kernels.memory_fusion import fusion_wait, fusion_notify, fusion_fence
from triton_dist.mega_kernel_ascend.kernels.ascendc.device import bind_fusion
import triton.language.extra.cann.extension as al

{fusion_bindings}

@triton_dist.jit
def mix_task_sync():
    # Must drain local pipelines before joining the cube and vectors.
    tl.debug_barrier()
    with al.scope(core_mode="vector"):
        al.sync_block_set("vector", "cube", 15, al.PIPE.PIPE_MTE3, al.PIPE.PIPE_S)
        al.sync_block_wait("cube", "vector", 14, al.PIPE.PIPE_S, al.PIPE.PIPE_S)
    with al.scope(core_mode="cube"):
        al.sync_block_wait("vector", "cube", 15, al.PIPE.PIPE_S, al.PIPE.PIPE_S)
        al.sync_block_set("cube", "vector", 14, al.PIPE.PIPE_FIX, al.PIPE.PIPE_S)
    tl.debug_barrier()

@triton_dist.jit
def kernel(ctxData):
    # === 1. Init ===
    ctx = Context(ctxData)
    block_idx = global_block_idx_mix()
    lctx = ctx.scoreboard_ref(block_idx)
    lctx.set_core_id(al.physical_core_id())
    lctx.set_block_id(global_block_idx())
    lctx.set_sub_block_id(al.sub_vec_id())
    lctx.set_global_block_id(block_idx)
    lctx.reset()
$PROFILE_INIT

    # === 2. Handshake ===
    lctx.set_status(STAGE_START)
    lctx.wait()
    lctx.set_status(STAGE_READY)
    lctx.set_status(STAGE_START_LOOP)

    # === 3. Wait DATA_MAIN_BASE ===
    wait_ts_ready()
    # The manager arms this stable pointer during the handshake.
    cond_addr = tl.load((lctx.v_ref.to(tl.uint64) + lctx.COND_ADDR_OFFSET).to(tl.pointer_type(tl.uint64)))
    # SetSyncBaseAddr (TODO)

    # === 4. Main loop ===
    ring_idx = tl.cast(0, tl.uint64)
    running = True
$PREDISPATCH_INIT

    dmb_low = tl.cast(0, tl.int32)
    while running:
        # Consume the published batch before reading the producer register again.
        if ring_idx == dmb_low:
            dmb = query_ts_condition()
            dmb_low = (dmb & 0xFFFFFFFF).to(tl.int32)

        if ring_idx != dmb_low:
            idx = ring_idx % TASK_RING_SIZE
            ring = lctx.fetch_task(idx)
            header = ring.get_dispatch_header()
            op_id = (header >> 48).to(tl.int32)
            ring_idx = ring_idx + 1

            if op_id == QUIT_OPCODE:
                running = False
            else:
                # Read the dispatch fields from the ring TaskEle; args come
                # from TaskEle.data (or the op's tiling region when data==0).
                tileid = ((header >> 32) & 0xFFFF).to(tl.int32)
                tilecnt = ((header >> 16) & 0xFFFF).to(tl.int32)
                dispatch_type = ring.get_dispatch_type()

                # Snapshot immutable task metadata before waiting, as the native
                # dispatcher does; input tensor reads still follow the wait.
                ios = ctxData + ring.args_offset()
                data = ring.get_data()
                # Use tl.uint64 to avoid the source and type check of tl.if
                if data != 0:
                    args = data
                else:
                    args = (ctxData + ring.tiling_offset()).to(tl.uint64)

                # === wait_deps wrapper===
$PREDISPATCH_WAIT

                # Invalidate this core's entire data cache before reading any
                # op input, so recycled-pool scalar reads never hit stale lines.
                dl.ascend.dcci(lctx.v_ref, 1, 0)

$PROFILE_BEGIN
                # TODO: replace op_id with task_type
$DISPATCH_CODE

                # === notify wrapper for A3 ===
                # lctx.release_tile(scoreboard, tile_id)
                tl.debug_barrier()
$PROFILE_END
$COMPLETION_CODE

    # === 5. Quit ===
    lctx.set_lastInfo(ctx.opcontext_ref(0).addr())
$PROFILE_FINISH
    lctx.quit()
""")


def _placeholder_indent(template: str, placeholder: str = _DISPATCH_PLACEHOLDER) -> str:
    """Leading whitespace of the template line that contains ``placeholder``."""
    for line in template.splitlines():
        if placeholder in line:
            return line[: line.index(placeholder)]
    raise ValueError(f"{placeholder!r} not found in megakernel template")


def _device_imports(pre_dispatch: bool, profile: bool, aligned: bool = False) -> str:
    names = []
    if pre_dispatch:
        names.extend(("mk_sync_wait", "notify_downstream"))
    if aligned:
        names.extend(("profile_clock", "profile_record", "profile_finish"))
    elif profile:
        names.extend(("profile_begin", "profile_end", "profile_finish"))
    if not names:
        return ""
    body = ",\n    ".join(names)
    return ("\nfrom triton_dist.mega_kernel_ascend.kernels.ascendc.device import (\n"
            f"    {body},\n)")


def _pre_dispatch_init(enabled: bool) -> str:
    return "    counters = ctx.counters_base()" if enabled else ""


def _mk_sync_wait(enabled: bool) -> str:
    if not enabled:
        return ""
    return textwrap.indent(textwrap.dedent(f"""        # === pre-dispatch dependency ready ===
        depend_info = ring.depend_info()
        launch_meta = ring.launch_meta()
        sync_meta = (launch_meta >> 32).to(tl.uint32)
        pre_notify = (depend_info != 0) & ((sync_meta & {TASK_SYNC_NEXT_SKIP_MASK}) == 0)
        mk_sync_wait(counters, depend_info, sync_meta)
        if pre_notify:
            lctx.notify_cond(COND_STEP_COMPLETION_ONLY, cond_addr)
    """), "                ")


def _completion_code(pre_dispatch: bool) -> str:
    if pre_dispatch:
        return textwrap.indent(textwrap.dedent(f"""            # NotifyScheduler: publish tile completion to AICPU first, so the
            # scheduler can overlap the next tile with downstream publication.
            # A pre-dispatch tile advances COND by two in total: pre_notify
            # (dependency-ready) already sent +1 above, so completion adds the
            # remaining +1; without pre_notify, completion sends +2 at once.
            if pre_notify:
                lctx.notify_cond(COND_STEP_COMPLETION_ONLY, cond_addr)
            else:
                lctx.notify_cond(COND_STEP_PRE_NOTIFY_AND_COMPLETION, cond_addr)

            # PublishTile -> notifyDownstream: release downstream data counters.
            # Successors may already be dispatched; they spin in mk_sync_wait
            # until these counters reach zero.
            dep_count = (sync_meta >> {TASK_SYNC_DEP_COUNT_SHIFT}) & {TASK_SYNC_DEP_COUNT_MASK}
            notify_downstream(depend_info, dep_count, counters)
        """), "                ")
    return textwrap.indent(textwrap.dedent("""        # A5 transport: advance this core's HBM cond slot
        lctx.notify_cond(COND_STEP_COMPLETION_ONLY, cond_addr)
    """), "                ")


def _profile_init(enabled: bool, aligned: bool = False) -> str:
    if not enabled:
        return ""
    init = ("    profile_metrics = ctx.profile_metrics_ref(block_idx)\n"
            "    profile_count = tl.full((), 0, tl.int32)")
    if aligned:
        init += "\n    profile_capture = ctx.profile_capture_enabled()"
    return init


def _profile_tick(name: str) -> str:
    return (f"                {name} = tl.full((), 0, tl.int64)\n"
            f"                if profile_capture:\n"
            f"                    {name} = profile_clock()")


def _profile_begin(enabled: bool) -> str:
    return ("                profile_begin(profile_metrics, profile_count, "
            "op_id, tileid)") if enabled else ""


def _profile_end(enabled: bool) -> str:
    if not enabled:
        return ""
    return ("                profile_end(profile_metrics, profile_count)\n"
            "                profile_count += 1")


def _profile_finish(enabled: bool, aligned: bool = False) -> str:
    if not enabled:
        return ""
    finish = "    profile_finish(profile_metrics, profile_count)"
    if aligned:
        return "    if profile_capture:\n" + textwrap.indent(finish, "    ")
    return finish


def _normalize_op_table(op_table: Union[OpTable, list]) -> Dict[int, OpTask]:
    if isinstance(op_table, Mapping):
        table = dict(op_table)
    else:
        table = {int(op_id): task for op_id, task in op_table}
    if not table:
        raise ValueError("op_table is empty: register at least one compute via ModelBuilder.make_*")
    return table


def _fusion_binding_name(entry):
    symbol, core = entry
    if (not isinstance(symbol, str) or not symbol.isidentifier() or
            not symbol.startswith("td_mk_fused_") or core not in ("cube", "vector")):
        raise ValueError("fusion entry requires a td_mk_fused_ symbol and cube/vector placement")
    return "_" + symbol


def _generate_for_each_task(task: OpTask, fusion_entry=None) -> str:
    """Run this op's ``codegen_<op>`` and sanity-check what it emitted."""
    if getattr(task, "fusion", None) is not None:
        if fusion_entry is None:
            return task.fusion.codegen()
        name = _fusion_binding_name(fusion_entry)
        return (f"with al.scope(core_mode={fusion_entry[1]!r}):\n"
                f"    {name}(ios.to(tl.uint64), args.to(tl.uint64), tileid.to(tl.int32), tilecnt.to(tl.int32))")
    code = registry.get_codegen(task.op_type)(task)
    if not isinstance(code, str) or not code.strip():
        raise ValueError(f"codegen for op_type={task.op_type!r} (op_id={task.op_id}) returned no code")
    code = code.strip()
    # The branch must call the compute the registry paired with this op;
    # otherwise the generated module would silently dispatch elsewhere.
    compute = registry.get_compute(task.op_type)
    name = getattr(compute, "__name__", None) or getattr(getattr(compute, "fn", compute), "__name__", "")
    if name and name not in code:
        raise ValueError(f"codegen for op_type={task.op_type!r} does not call {name!r}; emitted:\n{code}")
    return code


def _generate_dispatch_body(task: OpTask, fusion_entry=None, exported_call=None) -> str:
    if exported_call is not None:
        body = (
            f"dl.ascend.mk_dispatch_arm_call(_export_{exported_call.function.symbol}, "
            f"[ios, args, tileid, tilecnt], bind_sub_block={exported_call.bind_sub_block})"
        )
        if exported_call.function.mode == "mix":
            body = f"mix_task_sync()\n{body}"
        return body
    body = _generate_for_each_task(task, fusion_entry)
    if getattr(task, "is_mix", False):
        body = f"mix_task_sync()\n{body}"
    return body


def _generate_dispatch_code(op_table: Dict[int, OpTask], fusion_entries=None, *, exported_calls: Mapping[int, PrebuiltCall] | None = None) -> str:
    """Generate a bisection tree on dispatch_type (dense per-body ID).

    OpTask.dispatch_type is assigned by ModelBuilder._register_op from the
    codegen body hash: ops sharing (kernel, constexpr, template) share one
    type ID and one branch. Adding instances of existing types keeps the
    ID set (and therefore the generated source) unchanged, so the dispatch
    artifact cache hits without recompilation. Changing a constexpr changes
    the body hash, producing a new ID and a new branch — cache miss.

    The bisection bounds depth at O(log K) where K = distinct bodies; the
    leaf level uses plain equality on dispatch_type.
    """
    # Collect distinct branches: type_id -> body. Generate the FULL body
    # for every op (including exported symbol / mix wrapper) before
    # deduplicating, then verify that same-tid ops produce identical
    # bodies — a mismatch means the registration-time hash missed export
    # metadata and the dispatch would silently route to the wrong kernel.
    branches: Dict[int, str] = {}
    for op_id in sorted(op_table):
        task = op_table[op_id]
        tid = task.dispatch_type
        body = _generate_dispatch_body(task, (fusion_entries or {}).get(op_id),
                                       (exported_calls or {}).get(op_id))

        if tid in branches:
            if branches[tid] != body:
                raise ValueError(
                    f"dispatch_type {tid} collision: op {op_id} "
                    f"({task.op_type}) produces a different body than the "
                    f"first op with this type — likely exported vs inline "
                    f"or different function.symbol/mode. The kernel would "
                    f"silently route to the wrong branch.")
            continue
        branches[tid] = body

    ids = sorted(branches.keys())

    def emit(entries):
        """Bisect on the entries parameter, never on the outer ids list."""
        if len(entries) > 4:
            mid = len(entries) // 2
            bound = entries[mid][0]
            return (f"if dispatch_type < {bound}:\n"
                    + textwrap.indent(emit(entries[:mid]), "    ")
                    + "\nelse:\n"
                    + textwrap.indent(emit(entries[mid:]), "    "))
        lines = []
        for i, (tid, body) in enumerate(entries):
            kw = "if" if i == 0 else "elif"
            lines.append(f"{kw} dispatch_type == {tid}:")
            lines.append(textwrap.indent(body, "    "))
        return "\n".join(lines)

    indent = _placeholder_indent(_MEGA_KERNEL_TEMPLATE.template)
    return textwrap.indent(emit(list(zip(ids, [branches[t] for t in ids]))), indent)


def make_mega_kernel_src(op_table: Union[OpTable, list], fusion_entries=None, *, exported_calls: Mapping[int, PrebuiltCall] | None = None) -> str:
    """Generate megakernel source from ``op_id`` (Graph node index) -> OpTask."""
    table = _normalize_op_table(op_table)
    pre_dispatch = pre_dispatch_enabled()
    profile = aicore_profile_enabled()
    aligned = profile and os.getenv("TD_GLM52_ALIGNED_PROFILE") == "1"
    completion = _completion_code(pre_dispatch)
    if aligned:
        # The ring slot may be reused after notify. Use only local scalars here.
        completion += ("\n                if profile_capture:\n"
                       "                    profile_record(profile_metrics, profile_count, op_id, tileid, "
                       "profile_start, profile_stop)\n"
                       "                    profile_count += 1")
    source = _MEGA_KERNEL_TEMPLATE.substitute(
        DEVICE_IMPORTS=_device_imports(pre_dispatch, profile, aligned),
        PROFILE_INIT=_profile_init(profile, aligned),
        PREDISPATCH_INIT=_pre_dispatch_init(pre_dispatch),
        PREDISPATCH_WAIT=_mk_sync_wait(pre_dispatch),
        PROFILE_BEGIN=_profile_tick("profile_start") if aligned else _profile_begin(profile),
        DISPATCH_CODE=textwrap.indent(
            textwrap.dedent(_generate_dispatch_code(
                table, fusion_entries, exported_calls=exported_calls)),
            "                ",
        ),
        PROFILE_END=_profile_tick("profile_stop") if aligned else _profile_end(profile),
        COMPLETION_CODE=completion,
        PROFILE_FINISH=_profile_finish(profile, aligned),
    )
    # Resolve symbol/placement in ordinary Python. The JIT body only sees
    # bound builtin functions and runtime scalar IO, never constexpr metadata.
    bindings = dict.fromkeys((fusion_entries or {}).values())
    source = source.replace(_FUSION_BINDINGS_PLACEHOLDER, "\n".join(
        f"{_fusion_binding_name(entry)} = bind_fusion({entry[0]!r}, {entry[1]!r})"
        for entry in bindings), 1)
    return source


class CodeGenerator:
    """Builds Blade megakernel Triton source from a compute op table."""

    def generate_code(self, op_table: Union[OpTable, list], fusion_entries=None, *, exported_calls: Mapping[int, PrebuiltCall] | None = None) -> str:
        """Generate megakernel source from registered compute mapping."""
        return make_mega_kernel_src(op_table, fusion_entries, exported_calls=exported_calls)
