# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""AscendC sparse attention and lightning indexer op builders."""
from __future__ import annotations


class AscendCAttentionBuilderMixin:
    """AscendC sparse attention and lightning indexer op builders."""

    def make_ascendc_kv_quant_sparse_flash_attention(
        self, query, key, value, sparse_indices, block_table, seq_q, seq_k,
        out, workspace, layer_id=0, op_name="ascendc_kv_quant_sparse_"
        "flash_attention", tiling=None, tiling_options=None, configs=None,
        **attrs,
    ):
        """AscendC MLA-absorb sparse FA decode (Mix kernel). Keyword attrs
        pass through to the vendor tiling (layout_query, layout_kv,
        scale_value, ...)."""
        del layer_id
        td = self._ascendc_tiling(
            "kv_quant_sparse_flash_attention",
            [query, key, value, sparse_indices, block_table, seq_q, seq_k],
            [out, workspace], attrs=attrs or None)
        assert all(t.is_contiguous() for t in (query, key, value, sparse_indices, block_table, seq_q, seq_k, out, workspace))
        return self._register_op(
            "ascendc_kv_quant_sparse_flash_attention",
            [[query, key, value, sparse_indices, block_table, seq_q, seq_k],
             [out, workspace]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(td.mkBatchSize)},
            tiling_options=tiling_options, configs=configs,
            extra_params=dict(attrs) or None)

    def make_ascendc_quant_lightning_indexer(
        self, query, key, weights, q_dequant_scale, k_dequant_scale, seq_q,
        seq_k, block_table, sparse_indices, workspace, layer_id=0,
        op_name="ascendc_quant_lightning_indexer", tiling=None,
        tiling_options=None, configs=None, **attrs,
    ):
        """AscendC DSA lightning indexer (Mix kernel). The 32KB embedded
        seq-length arrays pack as zeros; the ios seq tensors are what the
        device reads. Keyword attrs pass through to the vendor tiling."""
        del layer_id
        td = self._ascendc_tiling(
            "quant_lightning_indexer",
            [query, key, weights, q_dequant_scale, k_dequant_scale, seq_q,
             seq_k, block_table], [sparse_indices],
            attrs=attrs or None)
        assert all(t.is_contiguous() for t in (query, key, weights, q_dequant_scale, k_dequant_scale, seq_q, seq_k, block_table, sparse_indices, workspace))
        return self._register_op(
            "ascendc_quant_lightning_indexer",
            [[query, key, weights, q_dequant_scale, k_dequant_scale, seq_q,
              seq_k, block_table], [sparse_indices, workspace]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(td.bSize)},
            tiling_options=tiling_options, configs=configs,
            extra_params=dict(attrs) or None)


__all__ = ["AscendCAttentionBuilderMixin"]
