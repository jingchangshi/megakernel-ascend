# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade matmul-family codegen, laid out like ``mega_triton_kernel.tasks.linear``:
# one codegen per op even where several share a compute. ``Matmul`` /
# ``matmulA5`` / ``matmul_lmhead`` have no
# TD counterpart -- they are the Ascend docking ops -- and live here because
# they are the same kernel family.
from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.matmul import (
    matmul_colmajor_compute, matmul_compute, matmul_lmhead_compute,
    matmul_transpose_compute,
)
from ..tiling.ops.matmul import lmhead_panels


def _codegen_matmul(task: OpTask, compute_name: str) -> str:
    """Emit a matmul call; shape and outer geometry arrive in ``args``."""
    return f"""
{compute_name}(ios, args, tileid, tilecnt,
               BLOCK_SIZE_M={task.inner_block["BLOCK_SIZE_M"]},
               BLOCK_SIZE_N={task.inner_block["BLOCK_SIZE_N"]},
               BLOCK_SIZE_K={task.inner_block["BLOCK_SIZE_K"]})
"""


def codegen_matmul_colmajor(task: OpTask) -> str:
    block = task.inner_block
    m, k = map(int, task.io_tensors[0][0].shape)
    n = int(task.io_tensors[0][1].shape[0])
    # A short NextN projection reads each BF16 weight once. Keep the
    # default cache policy for small weights and multi-row-block prefill.
    stream_weight = (task.op_type == "matmul_colmajor" and m <= block["BLOCK_SIZE_M"]
                     and n * k * 2 >= 128 * 1024 * 1024)
    return f"""
matmul_colmajor_compute(ios, args, tileid, tilecnt,
                        BLOCK_SIZE_M={block["BLOCK_SIZE_M"]},
                        BLOCK_SIZE_N={block["BLOCK_SIZE_N"]},
                        BLOCK_SIZE_K={block["BLOCK_SIZE_K"]},
                        K={k}, STREAM_WEIGHT={stream_weight})
"""


def codegen_matmul(task: OpTask) -> str:
    return _codegen_matmul(task, "matmul_compute")


def codegen_mlp_fc1(task: OpTask) -> str:
    return codegen_matmul_colmajor(task)


def codegen_mlp_fc2(task: OpTask) -> str:
    return codegen_matmul_colmajor(task)


def codegen_qkv_proj(task: OpTask) -> str:
    return codegen_matmul_colmajor(task)


def codegen_o_proj(task: OpTask) -> str:
    return codegen_matmul_colmajor(task)


def codegen_matmul_lmhead(task: OpTask) -> str:
    a, b = task.io_tensors[0][:2]
    m, k = map(int, a.shape)
    pn, pk = lmhead_panels(m, int(b.shape[0]), k, task.inner_block)
    return f"""
matmul_lmhead_compute(ios, args, tileid, tilecnt,
                      BLOCK_SIZE_M={task.inner_block["BLOCK_SIZE_M"]},
                      BLOCK_SIZE_N={task.inner_block["BLOCK_SIZE_N"]},
                      BLOCK_SIZE_K={task.inner_block["BLOCK_SIZE_K"]},
                      K_SIZE={k}, PANEL_N={pn}, PANEL_K={pk})
"""


def codegen_matmul_transpose(task: OpTask) -> str:
    a, b = task.io_tensors[0]
    m, batches, k = map(int, a.shape)
    return f"""
matmul_transpose_compute(ios, args, tileid, tilecnt,
                         BLOCK_SIZE_M={task.inner_block["BLOCK_SIZE_M"]},
                         BLOCK_SIZE_N={task.inner_block["BLOCK_SIZE_N"]},
                         BLOCK_SIZE_K={task.inner_block["BLOCK_SIZE_K"]},
                         M_SIZE={m}, N_SIZE={int(b.shape[2])}, K_SIZE={k}, BATCH_SIZE={batches},
                         WORKERS={task.extra_params.get("workers", 0)})
"""


# The shared TLA kernel owns its L1 bank and Fixpipe events. Do not inject
# additional synchronization or infer UnitFlag pairs across K tails.
_COLMAJOR_OPTIONS = {"unit_flag": False, "disable_hivm_auto_inject_sync": True}

registry.register_op(op_type="matmul_colmajor", compute=matmul_colmajor_compute,
                     compiler_options=_COLMAJOR_OPTIONS,
                     codegen_func=codegen_matmul_colmajor, wire_op_name="Matmul",
                     device_core="aic",
                     tiling_spec_key="matmul.mn.nk",
                     io_policy=OpIOPolicy(
                         external=True, weight_input_indices=frozenset({1}), requires_bf16_io=True))

registry.register_op(op_type="mlp_fc1", compute=matmul_colmajor_compute,
                     compiler_options=_COLMAJOR_OPTIONS,
                     codegen_func=codegen_mlp_fc1, wire_op_name="Matmul",
                     device_core="aic",
                     tiling_spec_key="matmul.mn.nk.fc1",
                     io_policy=OpIOPolicy(
                         external=True, weight_input_indices=frozenset({1}), requires_bf16_io=True))

registry.register_op(op_type="mlp_fc2", compute=matmul_colmajor_compute,
                     compiler_options=_COLMAJOR_OPTIONS,
                     codegen_func=codegen_mlp_fc2, wire_op_name="Matmul",
                     device_core="aic",
                     tiling_spec_key="matmul.mn.nk.fc2",
                     io_policy=OpIOPolicy(
                         external=True, weight_input_indices=frozenset({1}), requires_bf16_io=True))

registry.register_op(op_type="qkv_proj", compute=matmul_colmajor_compute,
                     compiler_options=_COLMAJOR_OPTIONS,
                     codegen_func=codegen_qkv_proj, wire_op_name="Matmul",
                     device_core="aic",
                     tiling_spec_key="matmul.mn.nk",
                     io_policy=OpIOPolicy(
                         external=True, weight_input_indices=frozenset({1}), requires_bf16_io=True))

registry.register_op(op_type="o_proj", compute=matmul_colmajor_compute,
                     compiler_options=_COLMAJOR_OPTIONS,
                     codegen_func=codegen_o_proj, wire_op_name="Matmul",
                     device_core="aic",
                     tiling_spec_key="matmul.mn.nk",
                     io_policy=OpIOPolicy(
                         external=True, weight_input_indices=frozenset({1}), requires_bf16_io=True))

# Ascend docking ops: same kernel family, wire names fixed by the ops:: side.
registry.register_op(op_type="Matmul", compute=matmul_compute,
                     codegen_func=codegen_matmul, wire_op_name="Matmul",
                     device_core="aic",
                     tiling_spec_key="matmul.mn.kn",
                     io_policy=OpIOPolicy(
                         external=True, weight_input_indices=frozenset({1}), requires_bf16_io=True))

registry.register_op(op_type="matmulA5", compute=matmul_compute,
                     codegen_func=codegen_matmul, wire_op_name="matmulA5",
                     device_core="aic",
                     tiling_spec_key="matmul.mn.kn",
                     io_policy=OpIOPolicy(
                         external=True, weight_input_indices=frozenset({1}), requires_bf16_io=True))

registry.register_op(op_type="matmul_lmhead", compute=matmul_lmhead_compute,
                     codegen_func=codegen_matmul_lmhead, wire_op_name="matmul_lmhead",
                     device_core="aic",
                     tiling_spec_key="matmul.n.kn",
                     io_policy=OpIOPolicy(
                         external=True, weight_input_indices=frozenset({1}), requires_bf16_io=True))

# The per-head B operand is a derived projection weight, hence weight input 1.
registry.register_op(op_type="matmul_transpose", compute=matmul_transpose_compute,
                     codegen_func=codegen_matmul_transpose,
                     wire_op_name="matmul_transpose",
                     device_core="aic",
                     tiling_spec_key="matmul_transpose.batched.mn",
                     io_policy=OpIOPolicy(
                         external=True, weight_input_indices=frozenset({1}), requires_bf16_io=True))
