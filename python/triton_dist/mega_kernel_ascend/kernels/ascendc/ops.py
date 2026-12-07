# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# @triton.jit task wrappers: bind the blade megakernel task locals
# (ios, args, tileid, tilecnt) to the AscendC device entries via the
# ``ascendc`` namespace. ios holds the tensor GM addresses in the op's
# schema order (inputs then outputs); args holds the packed tiling struct
# produced by the op's ascendc tiling plugin.
#
# The flat names are load-bearing: the task codegen emits them verbatim and
# the registry's name check requires the codegen to call them by __name__.
# They deliberately keep the ascendc_ prefix -- a bare add_compute would
# collide with the triton-route add_compute in kernels/elementwise.py.
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al

from .device import (
    planned_all_gather,
    planned_all_reduce,
    abs,
    add,
    add_rms_norm,
    all_gather,
    all_reduce,
    dynamic_mx_quant,
    dynamic_quant_v2,
    gather_v2,
    indexer_rope,
    layer_norm_v4_a5,
    moe_finalize_routing_v2,
    moe_gating_topk,
    moe_init_routing_v3,
    moe_sort_expertidx_and_token_count,
    moe_dispatch,
    moe_combine,
    moe_metadata_exchange,
    rms_norm,
    rms_norm_dynamic_mxfp8,
    rms_norm_rope_scatter,
    scatter_update,
    swiglu_forward_2d,
    swiglu_group_quant,
    matmul_mxfp8,
    matmulA5,
    matmul_lmheadA5,
    matmulA5_f32_bf16,
    matmulA5_fp8,
    matmulA5_fp8_transB,
    matmul_transpose,
    grouped_matmul_w4a8,
    grouped_matmul_w4a8_n_tiles,
    grouped_matmul_w4a8_swiglu,
    grouped_matmul_w4a8_swiglu_n_tiles,
    matmul_rope,
    kv_quant_sparse_flash_attention,
    quant_lightning_indexer,
    equal,
    zeros_like,
    select_v2,
    concat_D,
    index,
    arg_max_v2,
    scatter_update_scalar,
)


@triton.jit
def ascendc_add_compute(ios, args, tileid, tilecnt):
    """Dispatch one row window to the AscendC add_impl device helper."""
    with al.scope(core_mode="vector"):
        add(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_add_rms_norm_compute(ios, args, tileid, tilecnt):
    """Dispatch one row window to the AscendC add_rms_norm_impl entry.
    """
    with al.scope(core_mode="vector"):
        add_rms_norm(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_abs_compute(ios, args, tileid, tilecnt):
    """Dispatch one row window to the AscendC abs_impl entry."""
    with al.scope(core_mode="vector"):
        abs(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_rms_norm_compute(ios, args, tileid, tilecnt):
    """Dispatch one row window to the AscendC rms_norm_forward_impl entry."""
    with al.scope(core_mode="vector"):
        rms_norm(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_gather_v2_compute(ios, args, tileid, tilecnt):
    """Dispatch one element window to the AscendC gather_v2_impl entry."""
    with al.scope(core_mode="vector"):
        gather_v2(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_layer_norm_v4_a5_compute(ios, args, tileid, tilecnt):
    """Dispatch one row block to the AscendC tiled_layer_norm_v4_a5_impl."""
    with al.scope(core_mode="vector"):
        layer_norm_v4_a5(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_dynamic_quant_v2_compute(ios, args, tileid, tilecnt):
    """Dispatch one core's rows to the AscendC tiled_dynamic_quant_v2_impl."""
    with al.scope(core_mode="vector"):
        dynamic_quant_v2(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_scatter_update_compute(ios, args, tileid, tilecnt):
    """Dispatch the scatter to the AscendC scatter_update_impl entry."""
    with al.scope(core_mode="vector"):
        scatter_update(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_swiglu_forward_2d_compute(ios, args, tileid, tilecnt):
    """Dispatch one row window to the AscendC swiglu_forward_impl entry."""
    with al.scope(core_mode="vector"):
        swiglu_forward_2d(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_indexer_rope_compute(ios, args, tileid, tilecnt):
    """Dispatch one token to the AscendC indexer_rope_impl entry."""
    with al.scope(core_mode="vector"):
        indexer_rope(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_dynamic_mx_quant_compute(ios, args, tileid, tilecnt):
    """Dispatch one tile to the AscendC tiled_dynamic_mx_quant_impl."""
    with al.scope(core_mode="vector"):
        dynamic_mx_quant(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_swiglu_group_quant_compute(ios, args, tileid, tilecnt):
    """Dispatch one expert lane to the AscendC swiglu_group_quant_impl."""
    with al.scope(core_mode="vector"):
        swiglu_group_quant(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_moe_gating_topk_compute(ios, args, tileid, tilecnt):
    """Dispatch one core's rows to the AscendC moe_gating_topk_impl entry."""
    with al.scope(core_mode="vector"):
        moe_gating_topk(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_moe_sort_expertidx_and_token_count_compute(ios, args, tileid,
                                                        tilecnt):
    """Dispatch the sort tile to the AscendC moe_sort_..._impl entry."""
    with al.scope(core_mode="vector"):
        moe_sort_expertidx_and_token_count(ios.to(tl.uint64),
                                            args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_moe_init_routing_v3_compute(ios, args, tileid, tilecnt):
    """Dispatch one core's rows to the AscendC moe_init_routing_v3_impl."""
    with al.scope(core_mode="vector"):
        moe_init_routing_v3(ios.to(tl.uint64), args.to(tl.uint64),
                            tileid, tilecnt)


@triton.jit
def ascendc_rms_norm_dynamic_mxfp8_compute(ios, args, tileid, tilecnt):
    """Dispatch one row tile to the AscendC rms_norm_dynamic_mxfp8_impl."""
    with al.scope(core_mode="vector"):
        rms_norm_dynamic_mxfp8(ios.to(tl.uint64), args.to(tl.uint64),
                               tileid, tilecnt)


@triton.jit
def ascendc_rms_norm_rope_scatter_compute(ios, args, tileid, tilecnt):
    """Dispatch one dual-phase tile to the AscendC rms_norm_rope_scatter."""
    with al.scope(core_mode="vector"):
        rms_norm_rope_scatter(ios.to(tl.uint64), args.to(tl.uint64),
                              tileid, tilecnt)


@triton.jit
def ascendc_moe_finalize_routing_v2_compute(ios, args, tileid, tilecnt):
    """Dispatch one core's rows to the AscendC moe_finalize_routing_v2."""
    with al.scope(core_mode="vector"):
        moe_finalize_routing_v2(ios.to(tl.uint64), args.to(tl.uint64),
                                tileid, tilecnt)


@triton.jit
def ascendc_all_gather_compute(ios, args, tileid, tilecnt):
    """Dispatch rank tileid's gather to the AscendC all_gather_kernel_impl."""
    with al.scope(core_mode="vector"):
        all_gather(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_all_reduce_compute(ios, args, tileid, tilecnt):
    """Dispatch chunk tileid's oneshot reduce to the AscendC allreduce_kernel_impl."""
    with al.scope(core_mode="vector"):
        all_reduce(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_moe_dispatch_compute(ios, args, tileid, tilecnt):
    """Dispatch peer-rank tileid's send/recv to the AscendC moe_dispatch_impl."""
    with al.scope(core_mode="vector"):
        moe_dispatch(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_moe_combine_compute(ios, args, tileid, tilecnt):
    """Dispatch peer-rank tileid's return to the AscendC moe_combine_impl."""
    with al.scope(core_mode="vector"):
        moe_combine(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_moe_metadata_exchange_compute(ios, args, tileid, tilecnt):
    """Dispatch the cumsum all-to-all to the AscendC moe_metadata_exchange_impl."""
    with al.scope(core_mode="vector"):
        moe_metadata_exchange(ios.to(tl.uint64), args.to(tl.uint64),
                              tileid, tilecnt)


@triton.jit
def ascendc_matmul_mxfp8_compute(ios, args, tileid, tilecnt):
    """Dispatch one tile to the AscendC matmul_mxfp8 entry."""
    with al.scope(core_mode="cube"):
        matmul_mxfp8(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_matmulA5_fp8_compute(ios, args, tileid, tilecnt):
    """Dispatch one worker to the AscendC tiled_matmulA5_fp8_impl entry."""
    with al.scope(core_mode="cube"):
        matmulA5_fp8(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_matmulA5_compute(ios, args, tileid, tilecnt):
    """Dispatch one tile to the AscendC matmulA5 entry."""
    with al.scope(core_mode="cube"):
        matmulA5(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_matmul_lmheadA5_compute(ios, args, tileid, tilecnt):
    """Dispatch one tile to the AscendC matmul_lmheadA5 entry."""
    with al.scope(core_mode="cube"):
        matmul_lmheadA5(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_matmulA5_f32_bf16_compute(ios, args, tileid, tilecnt):
    """Dispatch one tile to the AscendC matmulA5_f32_bf16 entry."""
    with al.scope(core_mode="cube"):
        matmulA5_f32_bf16(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_matmulA5_fp8_transB_compute(ios, args, tileid, tilecnt):
    """Dispatch one tile to the AscendC matmulA5_fp8_transB entry."""
    with al.scope(core_mode="cube"):
        matmulA5_fp8_transB(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_matmul_transpose_compute(ios, args, tileid, tilecnt):
    """Dispatch one tile to the AscendC matmul_transpose entry."""
    with al.scope(core_mode="cube"):
        matmul_transpose(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_grouped_matmul_w4a8_compute(ios, args, tileid, tilecnt):
    """Dispatch one tile to the AscendC grouped_matmul_w4a8 entry."""
    grouped_matmul_w4a8(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_grouped_matmul_w4a8_n_tiles_compute(ios, args, tileid, tilecnt):
    """Dispatch one worker to the N-tile grouped_matmul_w4a8 entry."""
    grouped_matmul_w4a8_n_tiles(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_grouped_matmul_w4a8_swiglu_compute(ios, args, tileid, tilecnt):
    """Dispatch one tile to the AscendC grouped_matmul_w4a8_swiglu entry."""
    grouped_matmul_w4a8_swiglu(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_grouped_matmul_w4a8_swiglu_n_tiles_compute(ios, args, tileid, tilecnt):
    """Dispatch one worker to the paired N-tile grouped_matmul_w4a8_swiglu entry."""
    grouped_matmul_w4a8_swiglu_n_tiles(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_matmul_rope_compute(ios, args, tileid, tilecnt):
    """Dispatch one tile to the AscendC matmul_rope entry."""
    matmul_rope(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_kv_quant_sparse_flash_attention_compute(ios, args, tileid, tilecnt):
    """Dispatch one tile to the AscendC kv_quant_sparse_flash_attention entry."""
    kv_quant_sparse_flash_attention(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_quant_lightning_indexer_compute(ios, args, tileid, tilecnt):
    """Dispatch one tile to the AscendC quant_lightning_indexer entry."""
    quant_lightning_indexer(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_equal_compute(ios, args, tileid, tilecnt):
    """Dispatch one element window to the AscendC equal_impl entry."""
    with al.scope(core_mode="vector"):
        equal(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_zeros_like_compute(ios, args, tileid, tilecnt):
    """Dispatch one row window to the AscendC zeros_like_impl entry."""
    with al.scope(core_mode="vector"):
        zeros_like(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_select_v2_compute(ios, args, tileid, tilecnt):
    """Dispatch one row window to the AscendC select_v2_impl entry."""
    with al.scope(core_mode="vector"):
        select_v2(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_concat_d_compute(ios, args, tileid, tilecnt):
    """Dispatch one row window to the AscendC concat_D_impl entry."""
    with al.scope(core_mode="vector"):
        concat_D(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_index_compute(ios, args, tileid, tilecnt):
    """Dispatch one row window to the AscendC index_impl entry."""
    with al.scope(core_mode="vector"):
        index(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_index_3d_compute(ios, args, tileid, tilecnt):
    """Dispatch one row window to the AscendC index_impl entry (3-D mode)."""
    with al.scope(core_mode="vector"):
        index(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_arg_max_v2_compute(ios, args, tileid, tilecnt):
    """Dispatch the arg-max task to the AscendC tiled_arg_max_v2_impl entry."""
    with al.scope(core_mode="vector"):
        arg_max_v2(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_scatter_update_scalar_compute(ios, args, tileid, tilecnt):
    """Dispatch the single-row update to the AscendC
    scatter_update_scalar_impl entry."""
    with al.scope(core_mode="vector"):
        scatter_update_scalar(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)

@triton.jit
def ascendc_planned_all_gather_compute(ios, args, tileid, tilecnt):
    with al.scope(core_mode="vector"):
        planned_all_gather(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)


@triton.jit
def ascendc_planned_all_reduce_compute(ios, args, tileid, tilecnt):
    with al.scope(core_mode="vector"):
        planned_all_reduce(ios.to(tl.uint64), args.to(tl.uint64), tileid, tilecnt)
