# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration for correctness-first KV-quant sparse attention."""

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ...kernels.kv_quant_sparse_flash_attention import (
    kv_quant_sparse_flash_attention_compute,
    kv_quant_sparse_flash_attention_streaming_compute,
    kv_quant_sparse_prepare_compute,
    kv_quant_sparse_pv_cube_compute,
    kv_quant_sparse_qk_cube_compute,
    kv_quant_sparse_softmax_compute,
)


def _query_dtype(task: OpTask) -> str:
    dtype = task.extra_params.get("query_dtype", "float16")
    return {"float16": "tl.float16", "bfloat16": "tl.bfloat16"}[dtype]


def _kv_dtype(task: OpTask) -> str:
    dtype = task.extra_params.get("key_dtype", "int8")
    return {
        "int8": "tl.int8",
        "float8_e4m3fn": "tl.float8e4nv",
        "hifloat8": "tl.uint8",
    }[dtype]


def _kv_is_hifloat8(task: OpTask) -> str:
    return str(task.extra_params.get("key_dtype") == "hifloat8")


def _kv_is_pa(task: OpTask) -> str:
    return str(task.extra_params.get("layout_kv", "BSND") == "PA_BSND")


def codegen_kv_quant_sparse_prepare(task: OpTask) -> str:
    return (
        "\nkv_quant_sparse_prepare_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_D={task.inner_block['BLOCK_D']}, "
        f"BLOCK_ROPE={task.inner_block['BLOCK_ROPE']}, "
        f"QUERY_DTYPE={_query_dtype(task)}, "
        f"KV_DTYPE={_kv_dtype(task)}, KV_IS_HIFLOAT8={_kv_is_hifloat8(task)}, "
        "KV_IS_PA=False, USE_VALID_PREFIX=False, IO_INDICES=(0, 1, 2, 3), "
        "BLOCK_TABLE_INDEX=4, PA_ARG_INDICES=(6, 7), LIVE_KV_ONLY=False)\n"
    )


def codegen_kv_quant_sparse_qk_cube(task: OpTask) -> str:
    return (
        "\nkv_quant_sparse_qk_cube_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M={task.inner_block['BLOCK_M']}, "
        f"BLOCK_N={task.inner_block['BLOCK_N']}, "
        f"BLOCK_K={task.inner_block['BLOCK_K']}, "
        f"QUERY_DTYPE={_query_dtype(task)}, "
        "SPARSE_INDICES_INDEX=-1, "
        "IO_INDICES=(0, 1, 2), ARG_INDICES=(0, 1, 2, 3, 4, 5, 6))\n"
    )


def codegen_kv_quant_sparse_softmax(task: OpTask) -> str:
    scale = float(task.extra_params["scale_value"])
    return (
        "\nkv_quant_sparse_softmax_compute(ios, args, tileid, tilecnt, "
        f"SOFTMAX_SCALE={scale!r}, "
        f"BLOCK_S={task.inner_block['BLOCK_S']}, "
        f"QUERY_DTYPE={_query_dtype(task)}, "
        "SPARSE_INDICES_INDEX=-1, STATS_INDEX=-1, EXP_INDEX=-1, "
        "ONLINE_STATS=False, IO_INDICES=(0, 1, 2), "
        "ARG_INDICES=(0, 1, 2, 3, 4))\n"
    )


def codegen_kv_quant_sparse_pv_cube(task: OpTask) -> str:
    return (
        "\nkv_quant_sparse_pv_cube_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M={task.inner_block['BLOCK_M']}, "
        f"BLOCK_N={task.inner_block['BLOCK_N']}, "
        f"BLOCK_K={task.inner_block['BLOCK_K']}, "
        f"QUERY_DTYPE={_query_dtype(task)}, OUTPUT_DTYPE={_query_dtype(task)}, "
        "SPARSE_INDICES_INDEX=-1, STATS_INDEX=-1, EXP_INDEX=-1, "
        "ONLINE_STATS=False, BLOCK_S=128, IO_INDICES=(0, 1, 2), "
        "ARG_INDICES=(0, 1, 2, 3, 4, 5))\n"
    )


registry.register_op(
    op_type="kv_quant_sparse_prepare",
    compute=kv_quant_sparse_prepare_compute,
    codegen_func=codegen_kv_quant_sparse_prepare,
    wire_op_name="kv_quant_sparse_prepare",
    device_core="aiv",
    tiling_spec_key="kv_quant_sparse_flash_attention.prepare",
    io_policy=OpIOPolicy(external=True),
)

registry.register_op(
    op_type="kv_quant_sparse_qk_cube",
    compute=kv_quant_sparse_qk_cube_compute,
    codegen_func=codegen_kv_quant_sparse_qk_cube,
    wire_op_name="kv_quant_sparse_qk_cube",
    device_core="aic",
    tiling_spec_key="kv_quant_sparse_flash_attention.qk_cube",
    io_policy=OpIOPolicy(external=True),
)

registry.register_op(
    op_type="kv_quant_sparse_softmax",
    compute=kv_quant_sparse_softmax_compute,
    codegen_func=codegen_kv_quant_sparse_softmax,
    wire_op_name="kv_quant_sparse_softmax",
    device_core="aiv",
    tiling_spec_key="kv_quant_sparse_flash_attention.softmax",
    io_policy=OpIOPolicy(external=True),
)

registry.register_op(
    op_type="kv_quant_sparse_pv_cube",
    compute=kv_quant_sparse_pv_cube_compute,
    codegen_func=codegen_kv_quant_sparse_pv_cube,
    wire_op_name="kv_quant_sparse_pv_cube",
    device_core="aic",
    tiling_spec_key="kv_quant_sparse_flash_attention.pv_cube",
    io_policy=OpIOPolicy(external=True),
)


def _query_dtype_str(task: OpTask) -> str:
    dtype = task.extra_params.get("query_dtype", "float16")
    return {"float16": "fp16", "bfloat16": "bf16"}[dtype]


def _kv_dtype_str(task: OpTask) -> str:
    dtype = task.extra_params.get("key_dtype", "int8")
    return {
        "int8": "int8",
        "float8_e4m3fn": "fp8",
        "hifloat8": "hifloat8",
    }[dtype]


def codegen_kv_quant_sparse_flash_attention(task: OpTask) -> str:
    block = task.inner_block
    kv_is_pa = task.extra_params.get("layout_kv", "BSND") == "PA_BSND"
    bs = int(task.extra_params.get("block_size", 0))
    max_blocks = int(task.extra_params.get("max_blocks", 0))
    bt_in_ub = kv_is_pa and (0 < max_blocks <= 256)
    pa_block_shift = (
        (bs.bit_length() - 1)
        if (kv_is_pa and bs > 0 and (bs & (bs - 1)) == 0)
        else -1
    )
    return (
        "\nkv_quant_sparse_flash_attention_compute("
        "ios, args, tileid, tilecnt, "
        f"BM={block['BM']}, BN={block['BN']}, GR={block['GR']}, "
        f"SOFTMAX_SCALE={float(task.extra_params['scale_value'])!r}, "
        f"QUERY_DTYPE_STR={_query_dtype_str(task)!r}, "
        f"KV_DTYPE_STR={_kv_dtype_str(task)!r}, "
        f"KV_IS_PA={kv_is_pa!r}, "
        f"DOUBLE_BUF_SP={bool(block['DOUBLE_BUF_SP'])!r}, "
        f"Q_PARTIAL={bool(block['Q_PARTIAL'])!r}, "
        f"PA_BLOCK_SHIFT={pa_block_shift!r}, "
        f"BT_IN_UB={bt_in_ub!r})\n"
    )


codegen_kv_quant_sparse_flash_attention_streaming = (
    codegen_kv_quant_sparse_flash_attention
)


registry.register_op(
    op_type="kv_quant_sparse_flash_attention",
    compute=kv_quant_sparse_flash_attention_compute,
    codegen_func=codegen_kv_quant_sparse_flash_attention,
    wire_op_name="kv_quant_sparse_flash_attention",
    device_core="mix",
    tiling_spec_key="kv_quant_sparse_flash_attention.query",
    io_policy=OpIOPolicy(external=True),
    compiler_options={
        "enable_auto_bind_sub_block": False,
        "enable_preload": False,
        "sanitize_overflow": False,
        "disable_hivm_auto_inject_sync": True,
    },
)


registry.register_op(
    op_type="kv_quant_sparse_flash_attention_streaming",
    compute=kv_quant_sparse_flash_attention_streaming_compute,
    codegen_func=codegen_kv_quant_sparse_flash_attention_streaming,
    wire_op_name="kv_quant_sparse_flash_attention",
    device_core="mix",
    tiling_spec_key="kv_quant_sparse_flash_attention.streaming_query",
    io_policy=OpIOPolicy(external=True),
    compiler_options={
        "enable_auto_bind_sub_block": False,
        "enable_preload": False,
        "sanitize_overflow": False,
        "disable_hivm_auto_inject_sync": True,
    },
)
