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
from typing import Dict, List, Mapping, Union

from .registry import registry
from .task_base import OpTask
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..models_blade.exports import PrebuiltCall

# op_id (Graph node index) -> OpTask, the blade counterpart of the task list
# ``mega_triton_kernel.core.code_generator.generate_code`` walks.
OpTable = Mapping[int, OpTask]

_DISPATCH_PLACEHOLDER = "{dispatch_code}"

def aicore_profile_enabled() -> bool:
    return os.getenv("ENABLE_PROFILE_AICORE", "").lower() in ("1", "on", "true")


_MEGA_KERNEL_TEMPLATE = """
import triton
import triton_dist
import triton.language as tl
import triton_dist.language as dl
from triton_dist.mega_kernel_ascend.kernels.task_context_blade import (
    Context, Scoreboard, global_block_idx_mix,
    global_block_idx, query_ts_condition, wait_ts_ready,
    STAGE_START, STAGE_AICPU_HS, STAGE_READY, STAGE_START_LOOP,
    STAGE_QUIT, STAGE_QUIT_ACK,
    QUIT_OPCODE, TASK_RING_SIZE,
)
from triton_dist.mega_kernel_ascend.kernels import *
import triton.language.extra.cann.extension as al

@triton_dist.jit
def mix_task_sync():
    # Must drain local pipelines before joining the cube and vectors.
    tl.debug_barrier()
    with al.scope(core_mode="vector"):
        al.sync_block_set("vector", "cube", 15, al.PIPE.PIPE_S, al.PIPE.PIPE_S)
        al.sync_block_wait("cube", "vector", 14, al.PIPE.PIPE_S, al.PIPE.PIPE_S)
    with al.scope(core_mode="cube"):
        al.sync_block_wait("vector", "cube", 15, al.PIPE.PIPE_S, al.PIPE.PIPE_S)
        al.sync_block_set("cube", "vector", 14, al.PIPE.PIPE_S, al.PIPE.PIPE_S)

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

    # === 2. Handshake ===
    lctx.set_status(STAGE_START)
    lctx.wait()
    lctx.set_status(STAGE_READY)
    lctx.set_status(STAGE_START_LOOP)

    # === 3. Wait DATA_MAIN_BASE ===
    wait_ts_ready()
    # SetSyncBaseAddr (TODO)

    # === 4. Main loop ===
    last_cond = tl.cast(0, tl.uint64)
    running = True

    while running:
        dmb = query_ts_condition()
        dmb_low = (dmb & 0xFFFFFFFF).to(tl.int32)

        if last_cond != dmb_low:
            idx = last_cond % TASK_RING_SIZE
            ring = lctx.fetch_task(idx)
            header = ring.get_dispatch_header()
            op_id = (header >> 48).to(tl.int32)

            if op_id == QUIT_OPCODE:
                running = False
            else:
                # Read the dispatch fields from the ring TaskEle; args come
                # from TaskEle.data (or the op's tiling region when data==0).
                tileid = ((header >> 32) & 0xFFFF).to(tl.int32)
                tilecnt = ((header >> 16) & 0xFFFF).to(tl.int32)

                # === wait_deps wrapper only for A3 ===
                # lctx.wait_deps(depend_info)

                ios = ctxData + ring.args_offset()
                data = ring.get_data()
                # Use tl.uint64 to avoid the source and type check of tl.if
                if data != 0:
                    args = data
                else:
                    args = (ctxData + ring.tiling_offset()).to(tl.uint64)

                # TODO: replace op_id with task_type
                {dispatch_code}

                # === notify wrapper for A3 ===
                # lctx.release_tile(scoreboard, tile_id)

                al.set_cond(last_cond + 1)
                last_cond = last_cond + 1

    # === 5. Quit ===
    lctx.set_lastInfo(ctx.opcontext_ref(0).addr())
    lctx.quit()
"""


def _placeholder_indent(template: str, placeholder: str = _DISPATCH_PLACEHOLDER) -> str:
    """Leading whitespace of the template line that contains ``placeholder``."""
    for line in template.splitlines():
        if placeholder in line:
            return line[: line.index(placeholder)]
    raise ValueError(f"{placeholder!r} not found in megakernel template")


def _normalize_op_table(op_table: Union[OpTable, list]) -> Dict[int, OpTask]:
    if isinstance(op_table, Mapping):
        table = dict(op_table)
    else:
        table = {int(op_id): task for op_id, task in op_table}
    if not table:
        raise ValueError("op_table is empty: register at least one compute via ModelBuilder.make_*")
    return table


def _generate_for_each_task(task: OpTask) -> str:
    """Run this op's ``codegen_<op>`` and sanity-check what it emitted."""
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


def _dispatch_guard(ids: List[int]) -> str:
    """One condition covering every op_id of a merged group (ids ascending).

    Contiguous groups (the builder's compaction guarantees them) collapse to
    a single range test; foreign tables fall back to an or-chain. Bitwise
    joins follow the kernel style for runtime-scalar conditions.
    """
    if len(ids) == 1:
        return f"op_id == {ids[0]}"
    if ids[-1] - ids[0] + 1 == len(ids):
        return f"(op_id >= {ids[0]}) & (op_id < {ids[-1] + 1})"
    return " | ".join(f"(op_id == {op_id})" for op_id in ids)


def _generate_dispatch_code(op_table: Dict[int, OpTask], exported_calls: Mapping[int, PrebuiltCall] | None = None) -> str:
    """Merge nodes with identical branch bodies, then bound AST depth.

    ``exported_calls`` maps op IDs to PrebuiltCall objects, emitted as external calls.

    op_id is the graph node index, so one op type used N times yields N
    branches -- and Triton reprocesses every branch, identical or not. When
    ``codegen_<op>`` emits byte-identical bodies (same compute call plus the
    same baked constexpr), those nodes share a single branch: per-node
    geometry still flows through ios/args at dispatch time, so sharing is
    behaviour-preserving. Bodies that embed per-node values never compare
    equal and simply stay separate.

    ModelBuilder._compact_dispatch_ids relabels ids so each group is one
    contiguous range; there the bisection below is plain middle-splitting
    (groups are disjoint ranges, so any split between groups routes every
    id to the partition holding its body). Tables with a non-contiguous
    group skip the bisection and emit flat or-guards, which is correct for
    any input. Python represents ``elif`` as a nested If node, so both paths
    bound the chain length.
    """
    groups: Dict[str, List[int]] = {}
    for op_id in sorted(op_table):
        task = op_table[op_id]
        is_mix = False
        if exported_calls is not None and op_id in exported_calls:
            call = exported_calls[op_id]
            is_mix = call.function.mode == "mix"
            body = (
                f"dl.ascend.extern_call_prebuilt_ta(_export_{call.function.symbol}, "
                f"[ios, args, tileid, tilecnt], bind_sub_block={call.bind_sub_block})"
            )
        else:
            #TODO: We should remove support for inling op task in dispatch arms.
            body = _generate_for_each_task(task)
        if is_mix:
            body = f"mix_task_sync()\n{body}\nmix_task_sync()"
        else:
            # Every task must finish its local work before publishing COND.
            body = f"{body}\ntl.debug_barrier()"
        groups.setdefault(body, []).append(op_id)
    parts = sorted(groups.items(), key=lambda item: item[1][0])
    contiguous = all(ids[-1] - ids[0] + 1 == len(ids) for _, ids in parts)

    def emit(entries):
        if contiguous and len(entries) > 4:
            middle = len(entries) // 2
            bound = entries[middle][1][0]
            return (f"if op_id < {bound}:\n"
                    + textwrap.indent(emit(entries[:middle]), "    ")
                    + "\nelse:\n"
                    + textwrap.indent(emit(entries[middle:]), "    "))
        lines = []
        for i, (body, ids) in enumerate(entries):
            kw = "if" if i == 0 else "elif"
            lines.append(f"{kw} {_dispatch_guard(ids)}:")
            lines.append(textwrap.indent(body, "    "))
        return "\n".join(lines)

    indent = _placeholder_indent(_MEGA_KERNEL_TEMPLATE)
    return textwrap.indent(emit(parts), indent)


def make_mega_kernel_src(op_table: Union[OpTable, list], *, exported_calls: Mapping[int, PrebuiltCall] | None = None) -> str:
    """Generate megakernel source from ``op_id`` (Graph node index) -> OpTask.
    """
    table = _normalize_op_table(op_table)
    indent = _placeholder_indent(_MEGA_KERNEL_TEMPLATE)
    # Replace the whole placeholder line so multi-line dispatch keeps one indent source.
    source = _MEGA_KERNEL_TEMPLATE.replace(
        f"{indent}{_DISPATCH_PLACEHOLDER}",
        _generate_dispatch_code(table, exported_calls),
        1,
    )
    # Compile-time opt-in: ordinary kernels have no timer calls or extra barriers.
    if aicore_profile_enabled():
        source = source.replace("import triton_dist.language as dl", """import triton_dist.language as dl
from triton_dist.mega_kernel_ascend.kernels.ascendc.device import (
    profile_begin, profile_end, profile_finish,
)""", 1)
        source = source.replace("    lctx.reset()", "    lctx.reset()\n    profile_metrics = ctx.profile_metrics_ref(block_idx)\n    profile_count = tl.full((), 0, tl.int32)", 1)
        source = source.replace("                # TODO: replace op_id with task_type", '''                profile_begin(profile_metrics, profile_count, op_id, tileid)
                # TODO: replace op_id with task_type''', 1)
        source = source.replace("                al.set_cond(last_cond + 1)", '''                profile_end(profile_metrics, profile_count)
                profile_count += 1
                al.set_cond(last_cond + 1)''', 1)
        source = source.replace("    lctx.quit()", '''    profile_finish(profile_metrics, profile_count)
    lctx.quit()''', 1)
    return source


class CodeGenerator:
    """Builds Blade megakernel Triton source from a compute op table."""

    def generate_code(self, op_table: Union[OpTable, list], *, exported_calls: Mapping[int, PrebuiltCall] | None = None) -> str:
        """Generate megakernel source from registered compute mapping."""
        return make_mega_kernel_src(op_table, exported_calls=exported_calls)
