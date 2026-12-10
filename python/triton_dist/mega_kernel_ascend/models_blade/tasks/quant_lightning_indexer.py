# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration for Quant Lightning Indexer."""

import torch

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ..tiling.ops.quant_lightning_indexer import query_block_rows
from ...kernels.quant_lightning_indexer import quant_lightning_indexer_compute


def _dtype_name(dtype) -> str:
    return str(dtype).lower()


def codegen_quant_lightning_indexer(task: OpTask) -> str:
    query, _, weights, query_scale, *_ = task.io_tensors[0]
    qk_name = _dtype_name(query.dtype)
    if query.dtype == torch.int8:
        qk_dtype, is_int8 = "tl.int8", 1
    elif qk_name == "torch.float8_e4m3fn":
        qk_dtype, is_int8 = "tl.float8e4nv", 0
    else:
        raise TypeError(f"unsupported query dtype {query.dtype}")
    dtype_map = {
        torch.float16: "tl.float16",
        torch.bfloat16: "tl.bfloat16",
        torch.float32: "tl.float32",
    }
    is_pa = int(str(task.extra_params.get("key_layout", "BSND")).upper() == "PA_BSND")
    return f"""
quant_lightning_indexer_compute(
    ios, args, tileid, tilecnt,
    BLOCK_S2={task.inner_block["BLOCK_S2"]},
    BLOCK_D={task.inner_block["BLOCK_D"]},
    BLOCK_G={task.inner_block["BLOCK_G"]},
    BLOCK_TOPK={task.inner_block["BLOCK_TOPK"]},
    BLOCK_TOPK_KEEP={task.inner_block["BLOCK_TOPK_KEEP"]},
    QK_DTYPE={qk_dtype}, WEIGHT_DTYPE={dtype_map[weights.dtype]},
    SCALE_DTYPE={dtype_map[query_scale.dtype]}, IS_INT8={is_int8}, IS_PA={is_pa},
    ENCODED_STRIDE={2 * int(task.io_tensors[1][3].shape[-1])}, QUERY_ROWS={query_block_rows(query)}, HEADS={int(query.shape[2])},
    INDICES_ONLY={bool(task.extra_params.get("indices_only", False))})
"""


registry.register_op(
    op_type="quant_lightning_indexer",
    compute=quant_lightning_indexer_compute,
    codegen_func=codegen_quant_lightning_indexer,
    wire_op_name="quant_lightning_indexer",
    device_core="mix",
    tiling_spec_key="quant_lightning_indexer.rows",
    io_policy=OpIOPolicy(external=True, workspace_output_indices=frozenset({1, 2, 3})),
)
