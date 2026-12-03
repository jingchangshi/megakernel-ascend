################################################################################
#
# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# Permission is hereby granted, free of charge, to any person obtaining
# a copy of this software and associated documentation files
# (the "Software"), to deal in the Software without restriction,
# including without limitation the rights to use, copy, modify, merge,
# publish, distribute, sublicense, and/or sell copies of the Software,
# and to permit persons to whom the Software is furnished to do so,
# subject to the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
# IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
# CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
# TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
# SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
#
################################################################################
from typing import Any, Dict, List, Mapping, Optional, Tuple
import textwrap
from .registry import registry
from .task_base import TaskBase, CodeGenKey
from dataclasses import dataclass


@dataclass
class CodeGenOptions:
    enable_profiling: bool = False
    enable_runtime_scheduler: bool = False
    enalbe_task_prefetch: bool = False
    num_sub_vectors: int = 2
    use_exported_ops: bool = True


def make_mega_kernel_src(tasks_dispatch_code: str, task_types_and_str: Dict[int, str],
                         codegen_options: CodeGenOptions) -> str:
    """
        max_task_type: profiling use only
    """
    max_task_type = 0
    for k, v in task_types_and_str.items():
        max_task_type = max(max_task_type, k)
    scoreboard_wait_deps_task_type = max_task_type + 1
    task_decoding_task_type = scoreboard_wait_deps_task_type + 1
    task_types_and_str[scoreboard_wait_deps_task_type] = "scoreboard_wait_deps"
    task_types_and_str[task_decoding_task_type] = "task_decoding"

    enable_profiling = codegen_options.enable_profiling
    enalbe_task_prefetch = codegen_options.enalbe_task_prefetch
    enable_runtime_scheduler = codegen_options.enable_runtime_scheduler

    src = f"""
import triton
import triton_dist
import triton.language as tl
from triton_dist.mega_triton_kernel.kernels import *

from triton_dist.mega_triton_kernel.kernels.task_context import Scoreboard
from triton_dist.tools.profiler import Profiler
from triton_dist.language.extra.language_extra import tid

@triton_dist.jit
def FETCH_TASK(work_queues, idx, INT_PER_TASK, NUM_SMS, MAX_NUM_TENSOR_DIMS, ENABLE_RUNTIME_SCHEDUER=False):
    sm_id = tl.program_id(axis=0)
    TASK_TYPE_OFFSET = 0
    LAYER_ID_OFFSET = 1
    TASK_ID_OFFSET = 2
    TILE_ID_OR_START_OFFSET = 3
    DEPEND_ENTRY_START_OFFSET = 4
    DEPEND_ENTRY_END_OFFSET = 5
    IO_TENSORS_OFFSET = 6

    if not ENABLE_RUNTIME_SCHEDUER:
        offset = INT_PER_TASK * NUM_SMS

        task_type = tl.load(work_queues + idx * offset + sm_id * INT_PER_TASK + TASK_TYPE_OFFSET).to(tl.int32)
        layer_id = tl.load(work_queues + idx * offset + sm_id * INT_PER_TASK + LAYER_ID_OFFSET).to(tl.int32)
        task_id = tl.load(work_queues + idx * offset + sm_id * INT_PER_TASK + TASK_ID_OFFSET).to(tl.int32)
        tile_id_or_start = tl.load(work_queues + idx * offset + sm_id * INT_PER_TASK + TILE_ID_OR_START_OFFSET).to(tl.int32)
        depend_entry_start = tl.load(work_queues + idx * offset + sm_id * INT_PER_TASK + DEPEND_ENTRY_START_OFFSET).to(tl.int32)
        depend_entry_end = tl.load(work_queues + idx * offset + sm_id * INT_PER_TASK + DEPEND_ENTRY_END_OFFSET).to(tl.int32)
        io_tensors_ptr = work_queues + idx * offset + sm_id * INT_PER_TASK + IO_TENSORS_OFFSET
    else:
        task_type = tl.load(work_queues + idx * INT_PER_TASK + TASK_TYPE_OFFSET).to(tl.int32)
        layer_id = tl.load(work_queues + idx * INT_PER_TASK + LAYER_ID_OFFSET).to(tl.int32)
        task_id = tl.load(work_queues + idx * INT_PER_TASK + TASK_ID_OFFSET).to(tl.int32)
        tile_id_or_start = tl.load(work_queues + idx * INT_PER_TASK + TILE_ID_OR_START_OFFSET).to(tl.int32)
        depend_entry_start = tl.load(work_queues + idx * INT_PER_TASK + DEPEND_ENTRY_START_OFFSET).to(tl.int32)
        depend_entry_end = tl.load(work_queues + idx * INT_PER_TASK + DEPEND_ENTRY_END_OFFSET).to(tl.int32)
        io_tensors_ptr = work_queues + idx * INT_PER_TASK + IO_TENSORS_OFFSET
    
    task_base_info = TaskBaseInfo(io_tensors_ptr, task_type, layer_id, task_id, tile_id_or_start, depend_entry_start, depend_entry_end, MAX_NUM_TENSOR_DIMS)
    return task_base_info


@triton_dist.jit
def MEGA_TRITON_KERNEL(
    {"profiler_buf, # ensor<uint64>" if enable_profiling else ""}
    work_queue_start, # [1, ] int32, init with zero
    work_queues, # [MAX_INS, NUM_SMS, INS], int32
    num_tasks_per_wq, #[num_sms,]
    scoreboard_ptr,
    task_deps_ptr,  # [num_deps_entry_of_all_tasks, INT_PER_DEPS]

    INT_PER_DEPS: tl.constexpr,
    INT_PER_TASK: tl.constexpr,
    MAX_TASK_ID: tl.constexpr,
    MAX_NUM_TILES_PER_OP: tl.constexpr,
    MAX_NUM_TENSOR_DIMS: tl.constexpr,
    NUM_SMS: tl.constexpr,
    num_warps: tl.constexpr
):
    {f"profiler = Profiler.create(profiler_buf, 0, is_leader=(tid(0) == 0), ENABLE_PROFILING={enable_profiling})" if enable_profiling else ""}

    WARP_SIZE: tl.constexpr = 32
    NUM_THREADS: tl.constexpr = num_warps * WARP_SIZE
    scoreboard = Scoreboard(task_deps_ptr, INT_PER_DEPS, scoreboard_ptr, MAX_TASK_ID, MAX_NUM_TILES_PER_OP, tl.constexpr(1), NUM_THREADS)
    sm_id = tl.program_id(axis=0)

    {(
    '''
    num_tasks = tl.load(num_tasks_per_wq + 0)
    cur_task_idx = tl.atomic_add(work_queue_start, 1, scope="gpu", sem="release")
    ''' if enable_runtime_scheduler else
    '''
    num_tasks = tl.load(num_tasks_per_wq + sm_id)
    cur_task_idx = 0
    '''
    )}

    # early exit
    if cur_task_idx >= num_tasks:
        return

    cur_task_base_info = FETCH_TASK(work_queues, cur_task_idx, INT_PER_TASK, NUM_SMS, MAX_NUM_TENSOR_DIMS, ENABLE_RUNTIME_SCHEDUER={enable_runtime_scheduler})
    nxt_task_base_info = cur_task_base_info
    nxt_task_idx = cur_task_idx

    while cur_task_idx < num_tasks:

        {(
        f'''
        {'nxt_task_idx = tl.atomic_add(work_queue_start, 1, scope="gpu", sem="release")' if enable_runtime_scheduler else 'nxt_task_idx = cur_task_idx + 1'}
        if nxt_task_idx < num_tasks:
            nxt_task_base_info = FETCH_TASK(work_queues, nxt_task_idx, INT_PER_TASK, NUM_SMS, MAX_NUM_TENSOR_DIMS, ENABLE_RUNTIME_SCHEDUER={enable_runtime_scheduler})
        ''' if enalbe_task_prefetch else ''
        )}

        task_type = cur_task_base_info.task_type

        # task kernel need to set signal for each tile
        {f"profiler = profiler.record(is_start=True, task_type={scoreboard_wait_deps_task_type})" if enable_profiling else ""}
        scoreboard.wait_deps(cur_task_base_info)
        {f"profiler = profiler.record(is_start=False, task_type={scoreboard_wait_deps_task_type})" if enable_profiling else ""}

        #### run task ####
        task_base_info = cur_task_base_info
        {"profiler = profiler.record(is_start=True, task_type=task_type)" if enable_profiling else ""}
{textwrap.indent(tasks_dispatch_code.strip(), '        ')}
        {"profiler = profiler.record(is_start=False, task_type=task_type)" if enable_profiling else ""}

        # nxt task
        {(
        f'''
        {'cur_task_idx = tl.atomic_add(work_queue_start, 1, scope="gpu", sem="release")' if enable_runtime_scheduler else 'cur_task_idx = cur_task_idx + 1'}
        if cur_task_idx < num_tasks:
            cur_task_base_info = FETCH_TASK(work_queues, cur_task_idx, INT_PER_TASK, NUM_SMS, MAX_NUM_TENSOR_DIMS, ENABLE_RUNTIME_SCHEDUER={enable_runtime_scheduler})
        ''' if not enalbe_task_prefetch else
        '''
        cur_task_base_info = nxt_task_base_info
        cur_task_idx = nxt_task_idx
        '''
        )}
"""
    return src, task_types_and_str


class CodeGenerator:

    def __init__(self):
        self._condition_and_codes: Dict[int, List[Tuple[CodeGenKey, str]]] = {}
        self._variable_names: Dict[str, str] = {
            "layer_id": "task_base_info.layer_id",
            "task_id": "task_base_info.task_id",
            "task_type": "task_type",
        }
        self._task_types_and_str: Dict[int, str] = {}

    def generate_task_dispatch_code(self, condition: CodeGenKey, code: str, is_first_branch=True) -> str:
        if condition.only_use_task_type():
            return f"""
{'if' if is_first_branch else 'elif'} {self._variable_names["task_type"]} == {condition.task_type}: # {self._task_types_and_str[condition.task_type]}
{textwrap.indent(code.strip(), '    ')}
"""
        else:
            return f"""
{'if' if is_first_branch else 'elif'} {self._variable_names["task_type"]} == {condition.task_type}: # {self._task_types_and_str[condition.task_type]}
    if {self._variable_names["layer_id"]} == {condition.layer_id} and {self._variable_names["task_id"]} == {condition.task_id}:
{textwrap.indent(code.strip(), '        ')}
"""

    def generate_for_each_task(self, condition: CodeGenKey, code: str, is_first_branch=True):
        return f"""
{'if' if is_first_branch else 'elif'} {self._variable_names["layer_id"]} == {condition.layer_id} and {self._variable_names["task_id"]} == {condition.task_id}:
{textwrap.indent(code.strip(), '    ')}
"""

    def generate_for_each_task_type(self, key_and_tasks_list, is_first_branch=True) -> str:
        assert len(key_and_tasks_list) > 0
        same_code = True
        task_type = key_and_tasks_list[0][0].task_type
        for key, code in key_and_tasks_list:
            if code != key_and_tasks_list[0][1]:
                same_code = False
        if same_code:
            code = key_and_tasks_list[0][1]
            return f"""
{'if' if is_first_branch else 'elif'} {self._variable_names["task_type"]} == {task_type}: # {self._task_types_and_str[task_type]}
{textwrap.indent(code.strip(), '    ')}
"""
        else:
            # each op may split into multi task, these tasks have same (task_type, layer_id, task_id)
            # only need to generate code once for these tasks
            already_generated = set()
            all_codes = ""
            is_first_task = True
            for key, code in key_and_tasks_list:
                if key in already_generated:
                    continue
                already_generated.add(key)
                cur_code = self.generate_for_each_task(key, code, is_first_task)
                all_codes += cur_code
                is_first_task = False
            return f"""
{'if' if is_first_branch else 'elif'} {self._variable_names["task_type"]} == {task_type}: # {self._task_types_and_str[task_type]}
{textwrap.indent(all_codes.strip(), '    ')}
"""

    def generate_code(self, tasks: List['TaskBase'], codegen_options: CodeGenOptions,
                      backend: str = "cuda",
                      exported_calls: Optional[Mapping[int, Any]] = None):
        if backend == "npu":
            return self._generate_code_ascend(tasks, codegen_options, exported_calls=exported_calls)

        self._condition_and_codes.clear()
        self._task_types_and_str.clear()

        for task in tasks:
            key = task.get_codegen_key(task.layer_id, task.task_id)
            assert isinstance(key, CodeGenKey)
            task_type = type(task)
            code = registry.get_codegen(task_type, backend=backend)(task)
            if key.task_type not in self._condition_and_codes:
                self._condition_and_codes[key.task_type] = []
            self._condition_and_codes[key.task_type].append((key, code))
            self._task_types_and_str[key.task_type] = task_type.__name__

        # TODO(zhengxuegui.0): branch optimization
        is_first_branch = True
        tasks_dispatch_code = ""

        for task_type, key_and_tasks_list in self._condition_and_codes.items():
            tasks_dispatch_code += self.generate_for_each_task_type(key_and_tasks_list, is_first_branch)
            is_first_branch = False

        mege_kernel_src, self._task_types_and_str = make_mega_kernel_src(tasks_dispatch_code, self._task_types_and_str,
                                                                         codegen_options)
        return mege_kernel_src, self._task_types_and_str

    def _generate_code_ascend(self, tasks: List['TaskBase'], codegen_options: CodeGenOptions,
                              exported_calls: Optional[Mapping[int, Any]] = None):
        """Ascend counterpart of the CUDA dispatch builder: splits AIC/AIV branches."""
        from .scheduler import resolve_core_type

        num_sub_vectors = int(getattr(codegen_options, "num_sub_vectors", 2))
        if num_sub_vectors <= 0:
            raise ValueError(f"num_sub_vectors must be positive, got {num_sub_vectors}")

        use_exported_ops = bool(getattr(codegen_options, "use_exported_ops", True))
        exported_map = exported_calls if (use_exported_ops and exported_calls) else {}

        task_codes: Dict[int, str] = {}
        task_names: Dict[int, str] = {}
        task_cores: Dict[int, str] = {}
        for task in tasks:
            task_type = type(task)
            tid = task_type.get_task_type_id()
            exported_call = exported_map.get(tid)
            if exported_call is not None:
                fn = exported_call.function
                bind_sub_block = getattr(exported_call, "bind_sub_block", -1)
                code = (
                    f"io_u64 = task_base_info.io_tensors_ptr.to(tl.uint64)\n"
                    f"dl.ascend.mk_dispatch_arm_call(\n"
                    f"    _export_{fn.symbol},\n"
                    f"    [io_u64, task_base_info.tile_id_or_start],\n"
                    f"    bind_sub_block={bind_sub_block},\n"
                    f")\n"
                    f"scoreboard.release_tile(task_base_info, task_base_info.tile_id_or_start)"
                )
            else:
                code = registry.get_codegen(task_type, backend="npu")(task).strip()

            prev_code = task_codes.get(tid)
            if prev_code is not None and prev_code != code:
                raise ValueError(
                    f"conflicting Ascend dispatch codegen for {task_type.__name__} "
                    f"(task_type_id={tid})"
                )
            task_codes[tid] = code
            task_names[tid] = task_type.__name__
            task_cores[tid] = resolve_core_type(task)

        def build_dispatch(core: str) -> str:
            blocks = []
            owner_codes = []
            for tid, code in task_codes.items():
                if task_cores[tid] != core:
                    continue
                owner_codes.append(code)
                branch = "if" if not blocks else "elif"
                blocks.append(f"{branch} task_type == {tid}:  # {task_names[tid]}\n"
                              f"{textwrap.indent(code, '    ')}")
            if owner_codes and all(code == owner_codes[0] for code in owner_codes):
                return owner_codes[0]
            return "\n".join(blocks) if blocks else "pass"

        src = make_mega_kernel_src_ascend(
            build_dispatch("aic"),
            build_dispatch("aiv"),
            codegen_options,
        )
        self._task_types_and_str = task_names
        return src, task_names


def make_mega_kernel_src_ascend(aic_dispatch_code: str, aiv_dispatch_code: str,
                                codegen_options: CodeGenOptions) -> str:
    """Ascend MIX counterpart of :func:`make_mega_kernel_src`.

    Emits ``MEGA_TRITON_KERNEL`` with independent AIC (cube) and AIV (vector)
    queues and per-core ``al.scope(core_mode=...)`` blocks.  Each task's
    1D compact scoreboard base ``task_sb_base`` is precomputed on host and stored
    in descriptor slot ``[1]``, while ``SCOREBOARD_DEP_STRIDE`` and
    ``ASCEND_SCOREBOARD_SLOT_STRIDE`` are statically baked so the kernel
    requires only two runtime scalar arguments (``INT_PER_TASK`` and
    ``num_active_blocks``).  Changing ``ASCEND_SCOREBOARD_SLOT_STRIDE`` alters
    the generated source string and automatically invalidates ``compile_dispatch``.
    When standalone exported ``DeviceFunction`` calls are supplied, operator
    arms emit ``dl.ascend.mk_dispatch_arm_call(...)`` followed by
    ``scoreboard.release_tile(...)``.
    """
    from . import scoreboard_layout
    from .task_base import MAX_NUM_TENSOR_DIMS

    num_sub_vectors = int(getattr(codegen_options, "num_sub_vectors", 2))
    dep_stride = int(scoreboard_layout.SCOREBOARD_DEP_STRIDE)
    slot_stride = int(scoreboard_layout.ASCEND_SCOREBOARD_SLOT_STRIDE)
    aic_block = textwrap.indent(aic_dispatch_code, " " * 28)
    aiv_block = textwrap.indent(aiv_dispatch_code, " " * 28)
    src = f"""
            # Ascend MIX megakernel (SCOREBOARD_DEP_STRIDE={dep_stride}, ASCEND_SCOREBOARD_SLOT_STRIDE={slot_stride})
            import triton
            import triton_dist
            import triton.language as tl
            import triton.language.extra.cann.extension as al
            import triton_dist.language as dl

            from triton_dist.mega_triton_kernel.kernels import *
            from triton_dist.mega_triton_kernel.kernels.task_context import (
                Scoreboard,
                TaskBaseInfo,
            )

            @triton_dist.jit
            def MEGA_TRITON_KERNEL(
                aic_wq,
                aiv_wq,
                aic_counts,
                aiv_counts,
                scoreboard_ptr,
                task_deps_ptr,
                INT_PER_TASK,
                num_active_blocks,
            ):
                block_id = tl.program_id(axis=0)
                MAX_NUM_TENSOR_DIMS: tl.constexpr = {MAX_NUM_TENSOR_DIMS}
                SCOREBOARD_DEP_STRIDE: tl.constexpr = {dep_stride}
                ASCEND_SCOREBOARD_SLOT_STRIDE: tl.constexpr = {slot_stride}

                scoreboard = Scoreboard(task_deps_ptr, scoreboard_ptr)
                tl.static_assert(scoreboard.INT_PER_DEPS == SCOREBOARD_DEP_STRIDE)
                tl.static_assert(scoreboard.SLOT_STRIDE == ASCEND_SCOREBOARD_SLOT_STRIDE)

                # AIC and AIV have independent queue storage and cursors.
                # The compiler sees owner scopes, so SplitMixKernel keeps
                # synchronization and compute local to each core type.

                # -------------------------
                # AIC / Cube core
                # -------------------------
                with al.scope(core_mode="cube"):
                    aic_count = tl.load(aic_counts + block_id)
                    if aic_count > 0:
                        aic_idx = 0
                        while aic_idx < aic_count:
                            task_base_info = FETCH_TASK_AFFINE(
                                aic_wq, block_id, aic_idx, INT_PER_TASK,
                                num_active_blocks, MAX_NUM_TENSOR_DIMS,
                            )
                            task_type = task_base_info.task_type
                            scoreboard.wait_deps(task_base_info)
{aic_block}
                            aic_idx += 1

                # -------------------------
                # AIV / Vector core
                # -------------------------
                with al.scope(core_mode="vector"):
                    sub_id = al.sub_vec_id()

                    aiv_worker = block_id * {num_sub_vectors} + sub_id

                    aiv_count = tl.load(aiv_counts + aiv_worker)
                    if aiv_count > 0:
                        aiv_idx = 0
                        while aiv_idx < aiv_count:
                            task_base_info = FETCH_TASK_AFFINE(
                                aiv_wq, aiv_worker, aiv_idx, INT_PER_TASK,
                                num_active_blocks * {num_sub_vectors},
                                MAX_NUM_TENSOR_DIMS,
                            )
                            task_type = task_base_info.task_type
                            scoreboard.wait_deps(task_base_info)
{aiv_block}
                            aiv_idx += 1


            @triton_dist.jit
            def FETCH_TASK_AFFINE(
                work_queues,
                worker,
                idx,
                INT_PER_TASK,
                NUM_WORKERS,
                MAX_NUM_TENSOR_DIMS: tl.constexpr,
            ):
                base = (
                    work_queues
                    + idx * NUM_WORKERS * INT_PER_TASK
                    + worker * INT_PER_TASK
                )

                task_type = tl.load(base + 0).to(tl.int32)
                task_sb_base = tl.load(base + 1).to(tl.int32)
                task_id = tl.load(base + 2).to(tl.int32)
                tile_id = tl.load(base + 3).to(tl.int32)
                dep_l = tl.load(base + 4).to(tl.int32)
                dep_r = tl.load(base + 5).to(tl.int32)

                return TaskBaseInfo(
                    base + 6,
                    task_type,
                    task_sb_base,
                    task_id,
                    tile_id,
                    dep_l,
                    dep_r,
                    MAX_NUM_TENSOR_DIMS,
                )
            """
    return textwrap.dedent(src)
