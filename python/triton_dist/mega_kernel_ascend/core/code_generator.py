# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel source generator.
#
# Only generates source string; exec is done by ModelBuilder.
# Dispatch selects op_id (Graph node index) and calls named compute fns.
# Compute calls come from the op's own ``codegen_<op>`` (see
# ``models_blade/tasks``); declared cache maintenance runs on the same core
# before the compute call.
from __future__ import annotations

import textwrap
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
_SYNC_PLACEHOLDER = "{post_dispatch_sync}"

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
    QUIT_OPCODE, TASK_RING_SIZE, SINGLE_CACHE_LINE, CACHELINE_OUT,
)
from triton_dist.mega_kernel_ascend.kernels import *
import triton.language.extra.cann.extension as al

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
            op_id = ring.get_opId()

            if op_id == QUIT_OPCODE:
                running = False
            else:
                # Read the dispatch fields from the ring TaskEle; args come
                # from TaskEle.data (or the op's tiling region when data==0).
                tileid = ring.get_tileid()
                tilecnt = ring.get_tilecnt()
                opctx = ctx.opcontext_ref(op_id)

                # === wait_deps wrapper only for A3 ===
                # lctx.wait_deps(depend_info)

                ios = ctxData + opctx.args_offset()
                data = ring.get_data()
                # Use tl.uint64 to avoid the source and type check of tl.if
                if data != 0:
                    args = data
                else:
                    args = (ctxData + opctx.tiling_offset()).to(tl.uint64)

                # TODO: replace op_id with task_type
                {dispatch_code}

                # === notify wrapper for A3 ===
                # lctx.release_tile(scoreboard, tile_id)
                {post_dispatch_sync}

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
    refresh = _generate_cache_refresh(task)
    return f"{refresh}\n{code}" if refresh else code


def _generate_cache_refresh(task: OpTask) -> str:
    """Refresh selected IO cachelines before the compute on the same core."""
    if not task.cache_refresh_ranges:
        return ""
    refresh = "\n".join(f'''cache_workspace = tl.load(ios.to(tl.pointer_type(tl.uint64)) + {slot})
cache_first = cache_workspace - cache_workspace % 64
cache_lines = tl.cdiv(cache_workspace % 64 + {nbytes}, 64).to(tl.int32)
for cache_line in range(cache_lines):
    cache_ptr = (cache_first + cache_line.to(tl.uint64) * 64).to(tl.pointer_type(tl.uint8))
    dl.ascend.dcci(cache_ptr, SINGLE_CACHE_LINE, CACHELINE_OUT)''' for slot, nbytes in task.cache_refresh_ranges)
    return refresh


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


def _generate_post_dispatch_sync(
    op_table: OpTable, exported_calls: Mapping[int, PrebuiltCall] | None
) -> str:
    # Drain every task's local pipelines;
    pipe_all = "tl.debug_barrier()"
    # if we have at least one mix op, then we need to join cube and vec
    # before fetching next task
    mixed_ids = [op_id for op_id in sorted(op_table)
                 if exported_calls and op_id in exported_calls
                 and exported_calls[op_id].function.mode == "mix"]
    if not mixed_ids:
        return pipe_all
    return f"""{pipe_all}
if {_dispatch_guard(mixed_ids)}:
    with al.scope(core_mode="vector"):
        al.sync_block_set("vector", "cube", 15, al.PIPE.PIPE_S, al.PIPE.PIPE_S)
        al.sync_block_wait("cube", "vector", 14, al.PIPE.PIPE_S, al.PIPE.PIPE_S)
    with al.scope(core_mode="cube"):
        al.sync_block_wait("vector", "cube", 15, al.PIPE.PIPE_S, al.PIPE.PIPE_S)
        al.sync_block_set("cube", "vector", 14, al.PIPE.PIPE_S, al.PIPE.PIPE_S)"""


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
        if exported_calls is not None and op_id in exported_calls:
            call = exported_calls[op_id]
            body = (
                f"dl.ascend.extern_call_prebuilt_ta(_export_{call.function.symbol}, "
                f"[ios, args, tileid, tilecnt], bind_sub_block={call.bind_sub_block})"
            )
            refresh = _generate_cache_refresh(task)
            if refresh:
                body = f"{refresh}\n{body}"
        else:
            body = _generate_for_each_task(task)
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
    indent = _placeholder_indent(source, _SYNC_PLACEHOLDER)
    return source.replace(
        f"{indent}{_SYNC_PLACEHOLDER}",
        textwrap.indent(_generate_post_dispatch_sync(table, exported_calls), indent),
        1,
    )


class CodeGenerator:
    """Builds Blade megakernel Triton source from a compute op table."""

    def generate_code(self, op_table: Union[OpTable, list], *, exported_calls: Mapping[int, PrebuiltCall] | None = None) -> str:
        """Generate megakernel source from registered compute mapping."""
        return make_mega_kernel_src(op_table, exported_calls=exported_calls)
