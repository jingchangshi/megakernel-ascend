# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# AscendC-route task codegen: the branch body calls the wrapper kernel that
# routes to the bitcode implementation. Runtime geometry (the vendor tiling
# struct) is packed by the op's ascendc tiling plugin; ios marshalling is
# the standard external-tensor layout the driver already provides (inputs
# in schema order, then outputs -- see each op's make_ascendc_*).
from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.ascendc import (
    ascendc_abs_compute,
    ascendc_add_compute,
    ascendc_add_rms_norm_compute,
    ascendc_all_gather_compute,
    ascendc_planned_all_gather_compute,
    ascendc_planned_all_reduce_compute,
    ascendc_all_reduce_compute,
    ascendc_arg_max_v2_compute,
    ascendc_concat_d_compute,
    ascendc_dynamic_mx_quant_compute,
    ascendc_dynamic_quant_v2_compute,
    ascendc_equal_compute,
    ascendc_gather_v2_compute,
    ascendc_indexer_rope_compute,
    ascendc_index_compute,
    ascendc_index_3d_compute,
    ascendc_layer_norm_v4_a5_compute,
    ascendc_moe_finalize_routing_v2_compute,
    ascendc_moe_gating_topk_compute,
    ascendc_moe_init_routing_v3_compute,
    ascendc_moe_sort_expertidx_and_token_count_compute,
    ascendc_moe_dispatch_compute,
    ascendc_moe_combine_compute,
    ascendc_moe_metadata_exchange_compute,
    ascendc_rms_norm_compute,
    ascendc_rms_norm_dynamic_mxfp8_compute,
    ascendc_rms_norm_rope_scatter_compute,
    ascendc_scatter_update_compute,
    ascendc_scatter_update_scalar_compute,
    ascendc_select_v2_compute,
    ascendc_swiglu_forward_2d_compute,
    ascendc_swiglu_group_quant_compute,
    ascendc_zeros_like_compute,
)


def _register_op(*, compute, **kwargs):
    # These wrappers call one scalar native entry with TD's four-argument ABI.
    name = compute.__name__.removesuffix("_compute")
    symbol = {
        "ascendc_index_3d": "dtile_ascendc_index",
        "ascendc_concat_d": "dtile_ascendc_concat_D",
        "ascendc_planned_all_gather": "td_mk_all_gather_v4",
        "ascendc_planned_all_reduce": "td_mk_all_reduce_v4",
    }.get(name, "dtile_" + name)
    return registry.register_op(compute=compute, native_fusion_symbol=symbol, **kwargs)


def _codegen(compute):
    """Call the existing TD four-argument AscendC entry."""
    def codegen(task: OpTask) -> str:
        del task
        return f"\nascendc.{compute.__name__}(ios, args, tileid, tilecnt)\n"
    return codegen


_WAVE1_OPS = (
    # (op_type, vendor op name, compute, tiling spec key)
    ("ascendc_abs", "abs", ascendc_abs_compute, "ascendc_abs.rows"),
    ("ascendc_rms_norm", "rms_norm", ascendc_rms_norm_compute,
     "ascendc_rms_norm.rows"),
    ("ascendc_gather_v2", "gather_v2", ascendc_gather_v2_compute,
     "ascendc_gather_v2.rows"),
    ("ascendc_layer_norm_v4_a5", "layer_norm_v4_a5",
     ascendc_layer_norm_v4_a5_compute, "ascendc_layer_norm_v4_a5.rows"),
    ("ascendc_dynamic_quant_v2", "dynamic_quant_v2",
     ascendc_dynamic_quant_v2_compute, "ascendc_dynamic_quant_v2.rows"),
    ("ascendc_scatter_update", "scatter_update",
     ascendc_scatter_update_compute, "ascendc_scatter_update.rows"),
    ("ascendc_swiglu_forward_2d", "swiglu_forward_2d",
     ascendc_swiglu_forward_2d_compute, "ascendc_swiglu_forward_2d.rows"),
    ("ascendc_indexer_rope", "indexer_rope", ascendc_indexer_rope_compute,
     "ascendc_indexer_rope.rows"),
    ("ascendc_dynamic_mx_quant", "dynamic_mx_quant",
     ascendc_dynamic_mx_quant_compute, "ascendc_dynamic_mx_quant.rows"),
    ("ascendc_swiglu_group_quant", "swiglu_group_quant",
     ascendc_swiglu_group_quant_compute, "ascendc_swiglu_group_quant.rows"),
    ("ascendc_moe_gating_topk", "moe_gating_topk",
     ascendc_moe_gating_topk_compute, "ascendc_moe_gating_topk.rows"),
    ("ascendc_moe_sort_expertidx_and_token_count",
     "moe_sort_expertidx_and_token_count",
     ascendc_moe_sort_expertidx_and_token_count_compute,
     "ascendc_moe_sort_expertidx_and_token_count.rows"),
    ("ascendc_moe_init_routing_v3", "moe_init_routing_v3",
     ascendc_moe_init_routing_v3_compute,
     "ascendc_moe_init_routing_v3.rows"),
    ("ascendc_rms_norm_dynamic_mxfp8", "rms_norm_dynamic_mxfp8",
     ascendc_rms_norm_dynamic_mxfp8_compute,
     "ascendc_rms_norm_dynamic_mxfp8.rows"),
    ("ascendc_rms_norm_rope_scatter", "rms_norm_rope_scatter",
     ascendc_rms_norm_rope_scatter_compute,
     "ascendc_rms_norm_rope_scatter.rows"),
    ("ascendc_moe_finalize_routing_v2", "moe_finalize_routing_v2",
     ascendc_moe_finalize_routing_v2_compute,
     "ascendc_moe_finalize_routing_v2.rows"),
    ("ascendc_all_gather", "all_gather", ascendc_all_gather_compute,
     "ascendc_all_gather.rows"),
    ("ascendc_all_reduce", "all_reduce", ascendc_all_reduce_compute,
     "ascendc_all_reduce.rows"),
    ("ascendc_moe_dispatch", "moe_dispatch", ascendc_moe_dispatch_compute,
     "ascendc_moe_dispatch.rows"),
    ("ascendc_moe_combine", "moe_combine", ascendc_moe_combine_compute,
     "ascendc_moe_combine.rows"),
    ("ascendc_moe_metadata_exchange", "moe_metadata_exchange",
     ascendc_moe_metadata_exchange_compute,
     "ascendc_moe_metadata_exchange.rows"),
)

# MTP op set: index/index_3d and concat_d map to their own tiling entries
# (the vendor bundles register two schemas over one kernel each).
_MTP_OPS = (
    ("ascendc_equal", "equal", ascendc_equal_compute, "ascendc_equal.rows"),
    ("ascendc_zeros_like", "zeros_like", ascendc_zeros_like_compute,
     "ascendc_zeros_like.rows"),
    ("ascendc_select_v2", "select_v2", ascendc_select_v2_compute,
     "ascendc_select_v2.rows"),
    ("ascendc_concat_d", "concat_D_2d", ascendc_concat_d_compute,
     "ascendc_concat_d.rows"),
    ("ascendc_index", "index", ascendc_index_compute, "ascendc_index.rows"),
    ("ascendc_index_3d", "index_3d", ascendc_index_3d_compute,
     "ascendc_index_3d.rows"),
    ("ascendc_arg_max_v2", "arg_max_v2", ascendc_arg_max_v2_compute,
     "ascendc_arg_max_v2.rows"),
    ("ascendc_scatter_update_scalar", "scatter_update_scalar",
     ascendc_scatter_update_scalar_compute,
     "ascendc_scatter_update_scalar.rows"),
)

# Only buffers whose kernel contract treats them as scratch are managed.
_MEMORY_IO_POLICIES = {
    "ascendc_scatter_update": OpIOPolicy(external=True, alias_input_indices={0}),
    "ascendc_scatter_update_scalar": OpIOPolicy(external=True, alias_input_indices={0}),
    "ascendc_rms_norm_rope_scatter": OpIOPolicy(external=True, alias_input_indices={4}),
    "ascendc_moe_gating_topk": OpIOPolicy(external=True, workspace_input_indices={2}),
    "ascendc_moe_finalize_routing_v2": OpIOPolicy(external=True, workspace_input_indices={7}),
    "ascendc_all_reduce": OpIOPolicy(external=True, workspace_output_indices={1, 2},
                                    borrowed_workspace_outputs={1, 2}),
    "ascendc_all_gather": OpIOPolicy(external=True, workspace_input_indices={1},
                                    workspace_output_indices={1}, borrowed_workspace_outputs={1}),
}

for _op_type, _wire, _compute, _spec_key in _WAVE1_OPS + _MTP_OPS:
    _register_op(
        op_type=_op_type,
        device_core="aiv",
        compute=_compute,
        codegen_func=_codegen(_compute),
        wire_op_name=_wire,
        tiling_spec_key=_spec_key,
        io_policy=_MEMORY_IO_POLICIES.get(_op_type, OpIOPolicy(external=True)),
        static_fusion=_wire in {"all_reduce", "dynamic_mx_quant"})

_register_op(op_type="ascendc_add", compute=ascendc_add_compute,
                     codegen_func=_codegen(ascendc_add_compute),
                     device_core="aiv",
                     wire_op_name="Add",
                     tiling_spec_key="ascendc_add.rows",
                     io_policy=OpIOPolicy(external=True),
                     static_fusion=True)

_register_op(op_type="ascendc_add_rms_norm",
                     compute=ascendc_add_rms_norm_compute,
                     codegen_func=_codegen(ascendc_add_rms_norm_compute),
                     device_core="aiv",
                     wire_op_name="add_rms_norm",
                     tiling_spec_key="ascendc_add_rms_norm.rows",
                     io_policy=OpIOPolicy(external=True),
                     static_fusion=True)

from ...kernels.ascendc import (  # noqa: E402
    ascendc_matmul_mxfp8_compute,
    ascendc_matmulA5_fp8_compute,
    ascendc_matmulA5_compute,
    ascendc_matmul_lmheadA5_compute,
    ascendc_matmulA5_f32_bf16_compute,
    ascendc_matmulA5_fp8_transB_compute,
    ascendc_matmul_transpose_compute,
    ascendc_grouped_matmul_w4a8_compute,
    ascendc_grouped_matmul_w4a8_n_tiles_compute,
    ascendc_grouped_matmul_w4a8_swiglu_compute,
    ascendc_grouped_matmul_w4a8_swiglu_n_tiles_compute,
    ascendc_matmul_rope_compute,
    ascendc_kv_quant_sparse_flash_attention_compute,
    ascendc_quant_lightning_indexer_compute,
)

_register_op(
    op_type="ascendc_matmul_mxfp8",
    compute=ascendc_matmul_mxfp8_compute,
    codegen_func=_codegen(ascendc_matmul_mxfp8_compute),
    device_core="aic",
    wire_op_name="matmul_mxfp8",
    tiling_spec_key="ascendc_matmul_mxfp8.rows",
    io_policy=OpIOPolicy(external=True))
_register_op(
    op_type="ascendc_matmulA5_fp8",
    compute=ascendc_matmulA5_fp8_compute,
    codegen_func=_codegen(ascendc_matmulA5_fp8_compute),
    device_core="aic",
    wire_op_name="matmulA5_fp8",
    tiling_spec_key="ascendc_matmulA5_fp8.rows",
    io_policy=OpIOPolicy(external=True))
_register_op(
    op_type="ascendc_matmulA5",
    compute=ascendc_matmulA5_compute,
    codegen_func=_codegen(ascendc_matmulA5_compute),
    device_core="aic",
    wire_op_name="matmulA5",
    tiling_spec_key="ascendc_matmulA5.rows",
    io_policy=OpIOPolicy(external=True))
_register_op(
    op_type="ascendc_matmul_lmheadA5",
    compute=ascendc_matmul_lmheadA5_compute,
    codegen_func=_codegen(ascendc_matmul_lmheadA5_compute),
    device_core="aic",
    wire_op_name="matmul_lmheadA5",
    tiling_spec_key="ascendc_matmul_lmheadA5.rows",
    io_policy=OpIOPolicy(external=True))
_register_op(
    op_type="ascendc_matmulA5_f32_bf16",
    compute=ascendc_matmulA5_f32_bf16_compute,
    codegen_func=_codegen(ascendc_matmulA5_f32_bf16_compute),
    device_core="aic",
    wire_op_name="matmulA5_f32_bf16",
    tiling_spec_key="ascendc_matmulA5_f32_bf16.rows",
    io_policy=OpIOPolicy(external=True))
_register_op(
    op_type="ascendc_matmulA5_fp8_transB",
    compute=ascendc_matmulA5_fp8_transB_compute,
    codegen_func=_codegen(ascendc_matmulA5_fp8_transB_compute),
    device_core="aic",
    wire_op_name="matmulA5_fp8_transB",
    tiling_spec_key="ascendc_matmulA5_fp8_transB.rows",
    io_policy=OpIOPolicy(external=True))
_register_op(
    op_type="ascendc_matmul_transpose",
    compute=ascendc_matmul_transpose_compute,
    codegen_func=_codegen(ascendc_matmul_transpose_compute),
    device_core="aic",
    wire_op_name="matmul_transpose",
    tiling_spec_key="ascendc_matmul_transpose.rows",
    io_policy=OpIOPolicy(external=True))
_register_op(
    op_type="ascendc_grouped_matmul_down",
    compute=ascendc_grouped_matmul_w4a8_compute,
    codegen_func=_codegen(ascendc_grouped_matmul_w4a8_compute),
    device_core="mix",
    wire_op_name="tiled_grouped_matmul_down_w4a8",
    tiling_spec_key="tiled_grouped_matmul_down_w4a8.rows",
    io_policy=OpIOPolicy(external=True))
_register_op(
    op_type="ascendc_grouped_matmul_down_n_tiles",
    compute=ascendc_grouped_matmul_w4a8_n_tiles_compute,
    codegen_func=_codegen(ascendc_grouped_matmul_w4a8_n_tiles_compute),
    device_core="mix",
    wire_op_name="tiled_grouped_matmul_down_w4a8_n_tiles",
    tiling_spec_key="tiled_grouped_matmul_down_w4a8_n_tiles.rows",
    io_policy=OpIOPolicy(external=True))
_register_op(
    op_type="ascendc_grouped_matmul_gateup_swiglu",
    compute=ascendc_grouped_matmul_w4a8_swiglu_compute,
    codegen_func=_codegen(ascendc_grouped_matmul_w4a8_swiglu_compute),
    device_core="mix",
    wire_op_name="tiled_grouped_matmul_gateup_swiglu_w4a8",
    tiling_spec_key="tiled_grouped_matmul_gateup_swiglu_w4a8.rows",
    io_policy=OpIOPolicy(external=True))
_register_op(
    op_type="ascendc_grouped_matmul_gateup_swiglu_n_tiles",
    compute=ascendc_grouped_matmul_w4a8_swiglu_n_tiles_compute,
    codegen_func=_codegen(ascendc_grouped_matmul_w4a8_swiglu_n_tiles_compute),
    device_core="mix",
    wire_op_name="tiled_grouped_matmul_gateup_swiglu_w4a8_n_tiles",
    tiling_spec_key="tiled_grouped_matmul_gateup_swiglu_w4a8_n_tiles.rows",
    io_policy=OpIOPolicy(external=True))
_register_op(
    op_type="ascendc_matmul_rope",
    compute=ascendc_matmul_rope_compute,
    codegen_func=_codegen(ascendc_matmul_rope_compute),
    device_core="mix",
    wire_op_name="matmul_rope",
    tiling_spec_key="ascendc_matmul_rope.rows",
    io_policy=OpIOPolicy(external=True, workspace_output_indices=frozenset({1})))
_register_op(
    op_type="ascendc_kv_quant_sparse_flash_attention",
    compute=ascendc_kv_quant_sparse_flash_attention_compute,
    codegen_func=_codegen(ascendc_kv_quant_sparse_flash_attention_compute),
    device_core="mix",
    wire_op_name="kv_quant_sparse_flash_attention",
    tiling_spec_key="ascendc_kv_quant_sparse_flash_attention.rows",
    io_policy=OpIOPolicy(external=True, workspace_output_indices=frozenset({1})))
_register_op(
    op_type="ascendc_quant_lightning_indexer",
    compute=ascendc_quant_lightning_indexer_compute,
    codegen_func=_codegen(ascendc_quant_lightning_indexer_compute),
    device_core="mix",
    wire_op_name="quant_lightning_indexer",
    tiling_spec_key="ascendc_quant_lightning_indexer.rows",
    io_policy=OpIOPolicy(external=True, workspace_output_indices=frozenset({1})))


def _planned_all_gather_codegen(task):
    del task
    return "ascendc.ascendc_planned_all_gather_compute(ios, args, tileid, tilecnt)"


_register_op(
    op_type="planned_ascendc_all_gather", device_core="aiv", compute=ascendc_planned_all_gather_compute,
    codegen_func=_planned_all_gather_codegen, wire_op_name="td_planned_ascendc_all_gather",
    tiling_spec_key="ascendc_all_gather.rows",
    io_policy=OpIOPolicy(external=True, workspace_input_indices={1},
                        workspace_output_indices={1, 2}, borrowed_workspace_outputs={1, 2}))


def _planned_all_reduce_codegen(task):
    del task
    return "ascendc.ascendc_planned_all_reduce_compute(ios, args, tileid, tilecnt)"


_register_op(
    op_type="planned_ascendc_all_reduce", device_core="aiv", compute=ascendc_planned_all_reduce_compute,
    codegen_func=_planned_all_reduce_codegen, wire_op_name="td_planned_ascendc_all_reduce",
    tiling_spec_key="ascendc_all_reduce.rows",
    io_policy=OpIOPolicy(external=True, workspace_output_indices={1, 2}, borrowed_workspace_outputs={1, 2}),
    static_fusion=True)
