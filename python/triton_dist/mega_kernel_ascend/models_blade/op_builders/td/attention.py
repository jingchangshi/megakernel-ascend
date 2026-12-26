# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""TD sparse attention and lightning indexer op builders."""
from __future__ import annotations

import math
from typing import Optional, Sequence, TYPE_CHECKING

import torch

from .. import _checks

if TYPE_CHECKING:
    from ...tiling.selector import TilingOptions
    from ...tiling.types import TilingRequest


class TDAttentionBuilderMixin:
    """TD sparse attention and lightning indexer op builders."""

    def make_quant_lightning_indexer(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        weights: torch.Tensor,
        query_dequant_scale: torch.Tensor,
        key_dequant_scale: torch.Tensor,
        actual_seq_lengths_query: torch.Tensor,
        actual_seq_lengths_key: torch.Tensor,
        block_table: torch.Tensor,
        sparse_indices: torch.Tensor,
        workspace: Optional[torch.Tensor] = None,
        *,
        qk_workspace: Optional[torch.Tensor] = None,
        score_workspace: Optional[torch.Tensor] = None,
        sparse_count: int = 2048,
        sparse_mode: int = 3,
        key_layout: str = "BSND",
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register fixed-S1 MIX Quant Lightning Indexer.

        Cube computes per-head QK products; Vector applies scales and TopK.

        ``workspace`` stores one FP32 score for every logical ``(B,S1,S2)``
        position. Omit it for indices only: short rows need no scores,
        and longer rows keep only the scratch needed for selection.
        ``key_layout`` accepts contiguous ``BSND`` or paged ``PA_BSND``.
        """
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.quant_lightning_indexer import QUANT_LIGHTNING_INDEXER

        indices_only = workspace is None
        capacity = block_table.shape[1] * key.shape[1] if key_layout.upper() == "PA_BSND" else key.shape[1]
        if indices_only:
            workspace = self._allocate_tensor(
                QUANT_LIGHTNING_INDEXER.indices_workspace_shape(query, capacity, sparse_count),
                dtype=torch.float32, device=query.device,
                name="quant_lightning_indexer.selection_workspace",
            )
        if qk_workspace is None:
            qk_workspace = self._allocate_tensor(
                QUANT_LIGHTNING_INDEXER.qk_workspace_shape(query),
                dtype=torch.int32 if query.dtype == torch.int8 else torch.float32,
                device=query.device, name="quant_lightning_indexer.qk_workspace",
            )
        if score_workspace is None:
            score_workspace = self._allocate_tensor(
                QUANT_LIGHTNING_INDEXER.score_workspace_shape(workspace, capacity),
                dtype=torch.float32,
                device=query.device, name="quant_lightning_indexer.score_workspace",
            )
        _checks._assert_same_npu("quant_lightning_indexer", (
            query, key, weights, query_dequant_scale, key_dequant_scale,
            actual_seq_lengths_query, actual_seq_lengths_key, block_table,
            sparse_indices, workspace, qk_workspace, score_workspace,
        ))
        # The spec validates both this wrapper and the generic make_op path.
        return self._register_op(
            "quant_lightning_indexer",
            [[
                query, key, weights, query_dequant_scale, key_dequant_scale,
                actual_seq_lengths_query, actual_seq_lengths_key, block_table,
            ], [sparse_indices, workspace, qk_workspace, score_workspace]],
            tiling=tiling,
            tiling_fields={"TILE_ROWS": TILE_ROWS},
            tiling_options=tiling_options,
            configs=configs,
            extra_params={
                "indices_only": indices_only,
                "sparse_count": sparse_count,
                "sparse_mode": sparse_mode,
                "key_layout": key_layout,
            },
        )

    def make_kv_quant_sparse_flash_attention_cube(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        sparse_indices: torch.Tensor,
        block_table: torch.Tensor,
        actual_seq_lengths_query: torch.Tensor,
        actual_seq_lengths_kv: torch.Tensor,
        attention_out: torch.Tensor,
        *,
        scale_value: float = 0.041666666666666664,
        sparse_mode: int = 0,
        layout_query: str = "BSND",
        layout_kv: str = "BSND",
        key_dtype: str = "int8",
        tiling_options: Optional[TilingOptions] = None,
    ) -> int:
        """Register the staged AIV/AIC Phase-A attention pipeline.

        The stages are dequantize/gather (AIV), QK matmul (AIC), stable
        softmax (AIV), and PV matmul (AIC).  Intermediate tensors are explicit
        so Blade's OpGraph owns cross-engine ordering; the canonical mixed
        method instead fuses all four stages in one task.
        """
        assert query.ndim == 4 and query.shape[-1] == 576
        batch, q_seq, heads, _ = query.shape
        assert key.ndim == 4 and value.shape == key.shape
        assert key.shape[0] == batch and key.shape[2:] == (1, 656)
        assert sparse_indices.shape[:3] == (batch, q_seq, 1)
        assert sparse_indices.ndim == 4 and sparse_indices.shape[-1] > 0
        assert block_table.ndim == 2 and block_table.shape[0] == batch
        assert actual_seq_lengths_query.shape == (batch,)
        assert actual_seq_lengths_kv.shape == (batch,)
        assert attention_out.shape == (batch, q_seq, heads, 512)
        assert query.dtype == attention_out.dtype
        assert query.dtype in (torch.float16, torch.bfloat16)
        # Packed KV is a mixed-format 656-byte record, represented externally
        # as int8 storage even when its first 512 bytes encode FP8-E4M3FN.
        assert key.dtype == value.dtype == torch.int8
        assert key_dtype in ("int8", "float8_e4m3fn", "hifloat8")
        if key_dtype == "hifloat8":
            assert sparse_indices.shape[-1] == 2048, (
                "HiFloat8 sparse attention requires sparse_count == 2048"
            )
        assert sparse_indices.dtype == torch.int32
        assert block_table.dtype == torch.int32
        assert actual_seq_lengths_query.dtype == torch.int32
        assert actual_seq_lengths_kv.dtype == torch.int32
        assert bool(torch.all(actual_seq_lengths_query == q_seq).item()), (
            "staged KV sparse attention currently requires every query "
            "sequence to have its full padded length"
        )
        assert layout_query == "BSND" and layout_kv == "BSND"
        assert int(sparse_mode) in (0, 3), (
            "staged KV sparse attention supports sparse_mode 0 or 3"
        )
        assert float(scale_value) > 0.0
        tensors = (
            query, key, value, sparse_indices, block_table,
            actual_seq_lengths_query, actual_seq_lengths_kv, attention_out,
        )
        assert all(tensor.is_contiguous() for tensor in tensors)
        assert len({tensor.device for tensor in tensors}) == 1

        sparse_count = int(sparse_indices.shape[-1])
        selected_k = self._allocate_tensor(
            (batch, q_seq, sparse_count, 576),
            query.dtype, query.device, name="kv_sparse.selected_k",
        )
        selected_v = self._allocate_tensor(
            (batch, q_seq, sparse_count, 512),
            query.dtype, query.device, name="kv_sparse.selected_v",
        )
        scores = self._allocate_tensor(
            (batch, q_seq, heads, sparse_count),
            torch.float32, query.device, name="kv_sparse.scores",
        )
        probabilities = self._allocate_tensor(
            (batch, q_seq, heads, sparse_count),
            query.dtype, query.device, name="kv_sparse.probabilities",
        )
        # Graph nodes retain tensor objects; this explicit list also makes the
        # workspace lifetime obvious while the builder exists.
        if not hasattr(self, "_kv_sparse_cube_workspace"):
            self._kv_sparse_cube_workspace = []
        self._kv_sparse_cube_workspace.extend(
            (selected_k, selected_v, scores, probabilities)
        )

        common_extra = {
            "sparse_mode": int(sparse_mode),
            "layout_query": layout_query,
            "layout_kv": layout_kv,
            "query_dtype": (
                "bfloat16" if query.dtype == torch.bfloat16 else "float16"
            ),
            "key_dtype": key_dtype,
        }
        self._register_op(
            "kv_quant_sparse_prepare",
            [[key, sparse_indices], [selected_k, selected_v]],
            tiling_options=tiling_options,
            extra_params=common_extra,
        )
        self._register_op(
            "kv_quant_sparse_qk_cube",
            [[query, selected_k], [scores]],
            tiling_options=tiling_options,
            extra_params=common_extra,
        )
        self._register_op(
            "kv_quant_sparse_softmax",
            [[scores, actual_seq_lengths_kv], [probabilities]],
            tiling_options=tiling_options,
            extra_params={
                **common_extra,
                "scale_value": float(scale_value),
            },
        )
        return self._register_op(
            "kv_quant_sparse_pv_cube",
            [[probabilities, selected_v], [attention_out]],
            tiling_options=tiling_options,
            extra_params=common_extra,
        )

    def make_kv_quant_sparse_flash_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        sparse_indices: torch.Tensor,
        actual_seq_lengths_kv: torch.Tensor,
        selected_k: torch.Tensor,
        selected_v: torch.Tensor,
        scores: torch.Tensor,
        probabilities: torch.Tensor,
        attention_out: torch.Tensor,
        *,
        scale_value: float,
        sparse_mode: int = 0,
        key_dtype: str = "int8",
        block_table: Optional[torch.Tensor] = None,
        layout_kv: str = "BSND",
        block_size: int = 0,
        streaming: Optional[bool] = None,
        live_kv_only: bool = False,
        direct_l1_kv: bool = False,
        short_cube_kv: bool = False,
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
    ) -> int:
        """Register one shallow mixed V0/C1/V1/C2 op with caller-owned GM buffers.

        ``BSND`` stores each batch's KV records contiguously. ``PA_BSND``
        translates sparse logical token IDs through ``block_table`` before V0
        reads the packed records.

        Standalone calls default to staged attention. Pass ``streaming=True``
        for the on-chip route. The GLM Triton-D provider uses the streaming
        options for its paged TopK rows.

        ``live_kv_only`` requires valid sparse IDs followed by negative
        padding and leaves only the live prefix of selected K/V defined.
        ``direct_l1_kv`` skips those GM writes for rows with at most 128 live
        keys. ``short_cube_kv`` selects compact tiles for up to 64 live keys.
        """
        assert not direct_l1_kv or live_kv_only, "direct L1 KV requires a live TopK prefix"
        assert not short_cube_kv or direct_l1_kv, "short Cube tiling requires direct L1 KV"
        # GLM supplies paged TopK rows with valid IDs followed by padding.
        glm_provider = getattr(self, "provider_policy", {}).get(
            "kv_quant_sparse_flash_attention"
        )
        if (streaming is None and not live_kv_only and layout_kv == "PA_BSND"
                and glm_provider in ("td", "auto")):
            live_kv_only = direct_l1_kv = short_cube_kv = True
        streaming = bool(streaming) or live_kv_only
        assert query.ndim == 4 and query.shape[-1] == 576
        batch, q_seq, heads, _ = query.shape
        assert min(batch, q_seq, heads) > 0
        assert layout_kv in ("BSND", "PA_BSND")
        assert key.ndim == 4 and key.shape[2:] == (1, 656)
        assert key.shape[0] > 0 and key.shape[1] > 0 and key.dtype == torch.int8
        if layout_kv == "BSND":
            assert key.shape[0] == batch
            assert int(block_size) == 0
            if block_table is None:
                # Keep one stable input ABI. The kernel does not read this
                # placeholder unless PA_BSND is selected.
                block_table = actual_seq_lengths_kv
        else:
            assert int(block_size) > 0 and key.shape[1] == int(block_size)
            assert block_table is not None
            assert block_table.ndim == 2 and block_table.shape[0] == batch
            assert block_table.shape[1] > 0
            # PA_BSND callers may retain a capacity-sized physical cache while
            # block_table exposes only the active logical prefix.  Tiling uses
            # block_table for the logical KV capacity; retaining extra physical
            # blocks avoids a cache copy during graph capture.
            assert key.shape[0] >= batch * block_table.shape[1]
        assert block_table is not None and block_table.dtype == torch.int32
        assert key_dtype in ("int8", "float8_e4m3fn", "hifloat8")
        if key_dtype == "hifloat8":
            assert query.dtype == torch.float16, "HIFLOAT8 requires FP16 queries"
        assert sparse_indices.ndim == 4 and sparse_indices.shape[:3] == (batch, q_seq, 1)
        count = int(sparse_indices.shape[-1])
        assert count > 0 and sparse_indices.dtype == torch.int32
        assert actual_seq_lengths_kv.shape == (batch,) and actual_seq_lengths_kv.dtype == torch.int32
        assert query.dtype in (torch.float16, torch.bfloat16)
        assert selected_k.shape == (batch, q_seq, count, 576)
        assert selected_v.shape == (batch, q_seq, count, 512)
        assert scores.shape == probabilities.shape == (batch, q_seq, heads, count)
        assert query.dtype == selected_k.dtype == selected_v.dtype == probabilities.dtype
        assert attention_out.shape == (batch, q_seq, heads, 512)
        assert attention_out.dtype == query.dtype
        assert scores.dtype == torch.float32
        assert int(sparse_mode) in (0, 3)
        assert math.isfinite(float(scale_value)) and float(scale_value) >= 0
        inputs = [key, sparse_indices, query, actual_seq_lengths_kv, block_table]
        outputs = [selected_k, selected_v, scores, probabilities]
        tensors = (*inputs, *outputs, attention_out)
        assert all(t.is_contiguous() for t in tensors)
        assert len({t.device for t in tensors}) == 1
        extra_params = {
            "scale_value": float(scale_value), "sparse_mode": int(sparse_mode),
            "query_dtype": "bfloat16" if query.dtype == torch.bfloat16 else "float16",
            "key_dtype": key_dtype, "layout_kv": layout_kv,
            "block_size": int(block_size),
            "max_blocks": int(block_table.shape[1]) if layout_kv == "PA_BSND" else 0,
        }
        del streaming, live_kv_only, direct_l1_kv, short_cube_kv, outputs
        return self._register_op(
            "kv_quant_sparse_flash_attention",
            [inputs, [attention_out]],
            tiling=tiling,
            tiling_options=tiling_options,
            extra_params=extra_params,
        )


__all__ = ["TDAttentionBuilderMixin"]
