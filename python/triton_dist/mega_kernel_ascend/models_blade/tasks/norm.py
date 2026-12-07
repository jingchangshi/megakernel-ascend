# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade norm codegen, laid out like ``mega_triton_kernel.tasks.norm``.
# Blade's norm is the fused add + rms_norm that Ascend ``ops::add_rms_norm``
# docks with; rms_eps stays a compile-time parameter, as it is on the TD side.
from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.norm import add_rms_norm_compute, indexer_rope_compute, rms_norm_compute, rms_norm_rope_scatter_compute


def codegen_add_rms_norm(task: OpTask) -> str:
    from ..tiling.ops.add_rms_norm import reduction_mode

    rms_eps = task.extra_params.get("rms_eps", 1e-6)
    rows, width = map(int, task.io_tensors[0][0].shape)
    resident_groups = ((width + 63) // 64
                       if reduction_mode(rows, width) == 2
                       and task.inner_block['BLOCK_N'] >= width else 0)
    code = (
        f"\nadd_rms_norm_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M={task.inner_block['BLOCK_M']}, "
        f"BLOCK_N={task.inner_block['BLOCK_N']}, "
        f"EPSILON={rms_eps}, "
        f"REDUCTION_MODE={reduction_mode(rows, width)}, RESIDENT_GROUPS={resident_groups})\n"
    )
    return code


registry.register_op(op_type="add_rms_norm", compute=add_rms_norm_compute,
                     codegen_func=codegen_add_rms_norm,
                     wire_op_name="add_rms_norm",
                     device_core="aiv",
                     tiling_spec_key="add_rms_norm.rows",
                     compiler_options={"enable_fp_fusion": False},
                     static_fusion=True,
                     io_policy=OpIOPolicy(
                         external=True, weight_input_indices=frozenset({2})))


def codegen_rms_norm_rope_scatter(task: OpTask) -> str:
    rms_eps = task.extra_params.get("rms_eps", 1e-6)
    code = (
        f"\nrms_norm_rope_scatter_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_N={task.inner_block['BLOCK_N']}, "
        f"BLOCK_R={task.inner_block['BLOCK_R']}, "
        f"BLOCK_T={task.inner_block['BLOCK_T']}, "
        f"EPSILON={rms_eps})\n"
    )
    return code


registry.register_op(op_type="rms_norm_rope_scatter",
                     compute=rms_norm_rope_scatter_compute,
                     codegen_func=codegen_rms_norm_rope_scatter,
                     wire_op_name="rms_norm_rope_scatter",
                     device_core="aiv",
                     tiling_spec_key="rms_norm_rope_scatter.rows",
                     io_policy=OpIOPolicy(
                         external=True, weight_input_indices=frozenset({1}), alias_input_indices=frozenset({4})))


def codegen_indexer_rope(task: OpTask) -> str:
    """Inject only the compiled lane block; dimensions/strides stay runtime."""
    return (
        "\nindexer_rope_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_N={task.inner_block['BLOCK_N']})\n"
    )


registry.register_op(
    op_type="indexer_rope", compute=indexer_rope_compute,
    codegen_func=codegen_indexer_rope, wire_op_name="indexer_rope",
    device_core="aiv",
    tiling_spec_key="indexer_rope.rows", io_policy=OpIOPolicy(external=True),
)


def codegen_rms_norm(task: OpTask) -> str:
    inputs, outputs = task.io_tensors
    return (
        "rms_norm_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_N={task.inner_block['BLOCK_N']!r}, "
        f"CACHE_N={inputs[1].numel() <= task.inner_block['BLOCK_N']!r}, "
        f"DTYPE=tl.{str(inputs[0].dtype).removeprefix('torch.')}, "
        f"EPSILON={task.extra_params['epsilon']!r}, "
        f"WRITE_RSTD={task.extra_params['write_rstd']!r})"
    )


registry.register_op(
    op_type="rms_norm",
    compute=rms_norm_compute,
    codegen_func=codegen_rms_norm,
    wire_op_name="rms_norm",
    device_core="aiv",
    tiling_spec_key="rms_norm.rows",
    io_policy=OpIOPolicy(external=True, weight_input_indices=frozenset({1})),
    opgraph_omit_attrs=False,
    opgraph_omit_deps=False,
)
