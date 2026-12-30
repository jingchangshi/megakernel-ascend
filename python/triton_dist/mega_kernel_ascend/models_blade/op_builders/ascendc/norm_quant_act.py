# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""AscendC normalization, quantization, activation, and RoPE op builders."""
from __future__ import annotations

from typing import Optional, Sequence, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ...tiling.selector import TilingOptions
    from ...tiling.types import TilingRequest


class AscendCNormQuantActBuilderMixin:
    """AscendC normalization, quantization, activation, and RoPE op builders."""

    def make_ascendc_add_rms_norm(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        gamma: torch.Tensor,
        y: torch.Tensor,
        x: torch.Tensor,
        rstd: torch.Tensor,
        rms_eps: float = 1e-5,
        layer_id: int = 0,
        op_name: str = "ascendc_add_rms_norm",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route fused add + RMSNorm, matching the native route's
        ports: y = rms_norm(x1+x2)*gamma, x = x1+x2, rstd = [M, 1].
        """
        del layer_id
        assert x1.shape == x2.shape == y.shape == x.shape
        assert gamma.ndim == 1 and gamma.shape[0] == x1.shape[-1]
        assert rstd.ndim == 2 and rstd.shape[0] == x1.shape[0] and rstd.shape[1] == 1
        # Missing prebuilt ext raises loudly (see _ext_loader).
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc import (
            load_op_tiling_ext, make_ctx)
        ext = load_op_tiling_ext("add_rms_norm")
        ctx = make_ctx("add_rms_norm", [x1, x2, gamma], [y, x, rstd],
                       attrs={"epsilon": rms_eps})
        tiling_data, _ = ext.add_rms_norm_tiling(ctx)
        tile_rows = int(tiling_data.blockFactor)  # vendor geometry
        assert all(t.is_contiguous() for t in (x1, x2, gamma, y, x, rstd))
        return self._register_op(
            "ascendc_add_rms_norm",
            [[x1, x2, gamma], [y, x, rstd]],
            wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": tile_rows},
            tiling_options=tiling_options,
            configs=configs,
            extra_params={"epsilon": rms_eps},
        )

    def make_ascendc_rms_norm(
        self,
        x: torch.Tensor,
        gamma: torch.Tensor,
        y: torch.Tensor,
        rms_eps: float = 1e-5,
        head_dim: Optional[int] = None,
        num_heads: Optional[int] = None,
        stride: Optional[int] = None,
        offset: Optional[int] = None,
        layer_id: int = 0,
        op_name: str = "ascendc_rms_norm",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route RMSNorm: y = rms_norm(x) * gamma (rms_norm_forward
        device entry; per-head mode via head_dim/num_heads)."""
        del layer_id
        assert x.ndim == 2 and gamma.ndim == 1 and gamma.shape[0] == x.shape[1]
        assert y.shape == x.shape
        extra = {"epsilon": rms_eps}
        attrs = dict(extra)
        for key, value in (("head_dim", head_dim), ("num_heads", num_heads),
                           ("stride", stride), ("offset", offset)):
            if value is not None:
                extra[key] = int(value)
                attrs[key] = int(value)
        tiling_data = self._ascendc_tiling("rms_norm", [x, gamma], [y],
                                           attrs=attrs)
        assert x.is_contiguous() and gamma.is_contiguous() and y.is_contiguous()
        return self._register_op(
            "ascendc_rms_norm", [[x, gamma], [y]], wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.blockFactor)},
            tiling_options=tiling_options, configs=configs,
            extra_params=extra)

    def make_ascendc_layer_norm_v4_a5(
        self,
        x: torch.Tensor,
        normalized_shape: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
        y: torch.Tensor,
        mean: torch.Tensor,
        rstd: torch.Tensor,
        eps: float = 1e-6,
        layer_id: int = 0,
        op_name: str = "ascendc_layer_norm_v4_a5",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route LayerNorm (tiled_layer_norm_v4_a5_impl device
        entry, the A5 two-pass kernel).

        mean/rstd are [M, 1] F32; gamma/beta may be empty (nullptr path).
        """
        del layer_id
        assert y.shape == x.shape
        assert mean.shape == rstd.shape == (x.shape[0], 1)
        tiling_data = self._ascendc_tiling(
            "layer_norm_v4_a5", [x, normalized_shape, gamma, beta],
            [y, mean, rstd], attrs={"epsilon": eps})
        assert all(t.is_contiguous() for t in (x, normalized_shape, gamma, beta, y, mean, rstd))
        return self._register_op(
            "ascendc_layer_norm_v4_a5",
            [[x, normalized_shape, gamma, beta], [y, mean, rstd]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.aBlockFactor)},
            tiling_options=tiling_options, configs=configs,
            extra_params={"epsilon": eps})

    def make_ascendc_dynamic_quant_v2(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        scale: torch.Tensor,
        offset: torch.Tensor,
        is_symmetrical: int = 0,
        layer_id: int = 0,
        op_name: str = "ascendc_dynamic_quant_v2",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route per-token dynamic quant to FP8 (tiled_
        dynamic_quant_v2_impl device entry): y [M,N] FP8, scale/offset
        [M] F32."""
        del layer_id
        assert x.ndim == 2 and y.shape == x.shape
        assert scale.shape == offset.shape == (x.shape[0],)
        tiling_data = self._ascendc_tiling(
            "dynamic_quant_v2", [x], [y, scale, offset],
            attrs={"is_symmetrical": int(is_symmetrical)})
        assert x.is_contiguous() and y.is_contiguous() and scale.is_contiguous() and offset.is_contiguous()
        return self._register_op(
            "ascendc_dynamic_quant_v2", [[x], [y, scale, offset]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.rowPerHeadCore)},
            tiling_options=tiling_options, configs=configs,
            extra_params={"is_symmetrical": int(is_symmetrical)})

    def make_ascendc_dynamic_mx_quant(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        scale: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "ascendc_dynamic_mx_quant",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route MX FP8 quant (tiled_dynamic_mx_quant_impl entry):
        y [M,N] FP8_E4M3, scale [M, ceil(N/32/2), 2] FP8_E8M0."""
        del layer_id
        assert x.ndim == 2 and y.shape == x.shape
        assert scale.ndim == 3 and scale.shape[0] == x.shape[0]
        tiling_data = self._ascendc_tiling("dynamic_mx_quant", [x],
                                           [y, scale])
        assert x.is_contiguous() and y.is_contiguous() and scale.is_contiguous()
        return self._register_op(
            "ascendc_dynamic_mx_quant", [[x], [y, scale]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.rowNormalBlockNum)},
            tiling_options=tiling_options, configs=configs)

    def make_ascendc_rms_norm_dynamic_mxfp8(
        self,
        x: torch.Tensor,
        gamma: torch.Tensor,
        y: torch.Tensor,
        y_scale: torch.Tensor,
        rms_eps: float = 1e-5,
        layer_id: int = 0,
        op_name: str = "ascendc_rms_norm_dynamic_mxfp8",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route fused RMSNorm + MX FP8 quant (rms_norm_
        dynamic_mxfp8_impl device entry): x F32, y FP8_E4M3,
        y_scale FP8_E8M0."""
        del layer_id
        assert x.ndim == 2 and y.shape == x.shape
        assert gamma.ndim == 1 and gamma.shape[0] == x.shape[1]
        tiling_data = self._ascendc_tiling(
            "rms_norm_dynamic_mxfp8", [x, gamma], [y, y_scale],
            attrs={"epsilon": rms_eps})
        assert x.is_contiguous() and gamma.is_contiguous() and y.is_contiguous() and y_scale.is_contiguous()
        return self._register_op(
            "ascendc_rms_norm_dynamic_mxfp8", [[x, gamma], [y, y_scale]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.rowTile)},
            tiling_options=tiling_options, configs=configs,
            extra_params={"epsilon": rms_eps})

    def make_ascendc_rms_norm_rope_scatter(
        self,
        x: torch.Tensor,
        gamma: torch.Tensor,
        sin: torch.Tensor,
        cos: torch.Tensor,
        kv_kr_cache: torch.Tensor,
        cache_index: torch.Tensor,
        rms_eps: float = 1e-5,
        layer_id: int = 0,
        op_name: str = "ascendc_rms_norm_rope_scatter",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route fused RMSNorm+quant scatter / RoPE scatter into the
        packed KV-KR cache, in-place (blockrt calling convention: no separate
        update tensor -- the output is an alias manufactured from the cache.
        The kernel writes only the cache_index-hit slots and never reads the
        old cache, so non-hit slots must carry over by aliasing)."""
        del layer_id
        assert x.ndim == 2 and gamma.ndim == 1
        assert sin.ndim == 2 and cos.ndim == 2
        assert cache_index.ndim == 1 and cache_index.shape[0] == x.shape[0]
        kv_kr_cache_update = kv_kr_cache.detach().as_strided(
            kv_kr_cache.shape, kv_kr_cache.stride())
        tiling_data = self._ascendc_tiling(
            "rms_norm_rope_scatter",
            [x, gamma, sin, cos, kv_kr_cache, cache_index],
            [kv_kr_cache_update], attrs={"epsilon": rms_eps})
        assert all(t.is_contiguous() for t in (x, gamma, sin, cos, kv_kr_cache, cache_index, kv_kr_cache_update))
        return self._register_op(
            "ascendc_rms_norm_rope_scatter",
            [[x, gamma, sin, cos, kv_kr_cache, cache_index],
             [kv_kr_cache_update]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.rowTile)},
            tiling_options=tiling_options, configs=configs,
            extra_params={"epsilon": rms_eps})

    def make_ascendc_swiglu_forward_2d(
        self,
        x: torch.Tensor,
        group_list: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "ascendc_swiglu_forward_2d",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route SwiGLU on [M, 2N] -> [M, N]
        (swiglu_forward_impl device entry, struct ABI)."""
        del layer_id
        assert x.ndim == 2 and output.ndim == 2
        assert output.shape == (x.shape[0], x.shape[1] // 2)
        tiling_data = self._ascendc_tiling(
            "swiglu_forward_2d", [x, group_list], [output])
        assert x.is_contiguous() and group_list.is_contiguous() and output.is_contiguous()
        return self._register_op(
            "ascendc_swiglu_forward_2d", [[x, group_list], [output]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.rowLenPerTile)},
            tiling_options=tiling_options, configs=configs)

    def make_ascendc_swiglu_group_quant(
        self,
        x: torch.Tensor,
        group_list: torch.Tensor,
        expert_depend: torch.Tensor,
        y: torch.Tensor,
        y_scale: torch.Tensor,
        y_origin: torch.Tensor,
        expert: torch.Tensor,
        expert_tile_count: int = 32,
        layer_id: int = 0,
        op_name: str = "ascendc_swiglu_group_quant",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route grouped SwiGLU + MX quant (swiglu_group_quant_impl
        device entry): y FP8, y_scale E8M0, y_origin BF16, per expert lane."""
        del layer_id
        assert x.ndim == 2 and y.ndim == 2
        assert y.shape == (x.shape[0], x.shape[1] // 2)
        assert y_origin.shape == y.shape
        tiling_data = self._ascendc_tiling(
            "swiglu_group_quant", [x, group_list, expert_depend],
            [y, y_scale, y_origin, expert],
            attrs={"expert_tile_count": int(expert_tile_count)})
        assert all(t.is_contiguous() for t in (x, group_list, expert_depend, y, y_scale, y_origin, expert))
        return self._register_op(
            "ascendc_swiglu_group_quant",
            [[x, group_list, expert_depend],
             [y, y_scale, y_origin, expert]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.bs)},
            tiling_options=tiling_options, configs=configs,
            extra_params={"expert_tile_count": int(expert_tile_count)})

    def make_ascendc_indexer_rope(
        self,
        position: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        query_out: torch.Tensor,
        key_out: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "ascendc_indexer_rope",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route DSA indexer RoPE (interleave, 128-dim heads,
        64-dim rope): one tile per token (indexer_rope_impl entry)."""
        del layer_id
        assert position.ndim == 1 and query.ndim == 2 and key.ndim == 2
        assert query.shape[0] == key.shape[0] == position.shape[0]
        assert query_out.shape == query.shape and key_out.shape == key.shape
        self._ascendc_tiling(
            "indexer_rope", [position, query, key, cos_sin_cache],
            [query_out, key_out])
        assert all(t.is_contiguous() for t in (position, query, key, cos_sin_cache, query_out, key_out))
        return self._register_op(
            "ascendc_indexer_rope",
            [[position, query, key, cos_sin_cache], [query_out, key_out]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": 1},
            tiling_options=tiling_options, configs=configs)


__all__ = ["AscendCNormQuantActBuilderMixin"]
