# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Blade registration for Quant Lightning Indexer."""

from math import gcd

import torch

from ...core.registry import OpIOPolicy, registry
from ...core.task_base import OpTask
from ..tiling.ops.quant_lightning_indexer import key_window_tiles, query_block_rows
from ...kernels.quant_lightning_indexer import quant_lightning_indexer_compute


def _dtype_name(dtype) -> str:
    return str(dtype).lower()


def codegen_quant_lightning_indexer(task: OpTask) -> str:
    query, key, _, query_scale, *_ = task.io_tensors[0]
    qk_name = _dtype_name(query.dtype)
    if query.dtype == torch.int8:
        is_int8 = 1
    elif qk_name == "torch.float8_e4m3fn":
        is_int8 = 0
    else:
        raise TypeError(f"unsupported query dtype {query.dtype}")
    is_pa = int(str(task.extra_params.get("key_layout", "BSND")).upper() == "PA_BSND")
    width = int(task.inner_block["BLOCK_S2"])
    page = int(key.shape[1]) if is_pa else width
    # Both K and its scales require each tile to stay within one physical page.
    if is_pa and (width <= 0 or page < width or page % width):
        raise ValueError(f"PA_BSND requires BLOCK_S2 ({width}) to divide the page size ({page})")
    # A narrow tile has padding in UB. Only merge full, contiguous rows.
    scale_tiles = (gcd(16, page // width) if is_pa else 16) if width >= 64 else 1
    return f"""
quant_lightning_indexer_compute(
    ios, args, tileid, tilecnt,
    BLOCK_S2={task.inner_block["BLOCK_S2"]},
    BLOCK_D={task.inner_block["BLOCK_D"]},
    BLOCK_G={task.inner_block["BLOCK_G"]},
    BLOCK_TOPK={task.inner_block["BLOCK_TOPK"]},
    BLOCK_TOPK_KEEP={task.inner_block["BLOCK_TOPK_KEEP"]},
    LOCAL_CAP={task.inner_block["LOCAL_CAP"]},
    K_TILES={key_window_tiles(query, width)},
    FP16_SCALE={int(query_scale.dtype == torch.float16)},
    IS_INT8={is_int8}, IS_PA={is_pa}, BLOCK_SIZE={page}, SCALE_TILES={scale_tiles},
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
