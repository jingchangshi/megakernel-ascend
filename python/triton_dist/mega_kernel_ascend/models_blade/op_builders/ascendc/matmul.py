# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""AscendC matmul and grouped-matmul op builders."""
from __future__ import annotations


class AscendCMatmulBuilderMixin:
    """AscendC matmul and grouped-matmul op builders."""

    def make_ascendc_matmul_mxfp8(
        self, a, b, scale_a, scale_b, c, layer_id=0,
        op_name="ascendc_matmul_mxfp8", tiling=None,
        tiling_options=None, configs=None,
    ):
        """AscendC MX-FP8 matmul (a [M,K] e4m3, b NZ-packed [n/32,k/16,16,32],
        scales e8m0, c [M,N] f32)."""
        del layer_id
        td = self._ascendc_tiling(
            "matmul_mxfp8", [a, b, scale_a, scale_b], [c])
        assert all(t.is_contiguous() for t in (a, b, scale_a, scale_b, c))
        return self._register_op(
            "ascendc_matmul_mxfp8", [[a, b, scale_a, scale_b], [c]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(td.M)},
            tiling_options=tiling_options, configs=configs)

    def _ascendc_mm2(self, op, wire, a, b, c, *, tile_count=None, **kw):
        if tile_count is not None and (type(tile_count) is not int or tile_count <= 0):
            raise ValueError("AscendC matmul tile_count must be a positive integer")
        attrs = {} if tile_count is None else {"tile_count": tile_count}
        td = self._ascendc_tiling(wire, [a, b], [c], attrs=attrs,
                                  input_shape_overrides=kw.get("input_shape_overrides"))
        assert a.is_contiguous() and b.is_contiguous() and c.is_contiguous()
        return self._register_op(
            op, [[a, b], [c]], wire_op_name=kw.pop("op_name", wire),
            tiling=kw.pop("tiling", None),
            tiling_fields={"TILE_ROWS": int(td.M)},
            extra_params=attrs,
            **kw)

    def make_ascendc_matmul(self, a, b, c, **kw):
        """AscendC bf16 matmul (a [M,K], b [K,N], c [M,N] bf16)."""
        return self._ascendc_mm2("ascendc_matmulA5", "matmulA5", a, b, c, **kw)

    def make_ascendc_matmul_lmhead(self, a, b, c, **kw):
        """AscendC lm_head matmul (b stored [N,K] column-major)."""
        return self._ascendc_mm2("ascendc_matmul_lmheadA5",
                                 "matmul_lmheadA5", a, b, c, **kw)

    def make_ascendc_matmul_f32_bf16(self, a, b, c, **kw):
        """AscendC bf16 x bf16 -> f32 matmul (b [N,K] column-major)."""
        return self._ascendc_mm2("ascendc_matmulA5_f32_bf16",
                                 "matmulA5_f32_bf16", a, b, c, **kw)

    def make_ascendc_matmul_mxfp8_colmajor(self, a, b, scale_a, scale_b, c,
                                           *, tile_count=None, **kw):
        """AscendC MX-FP8 transB matmul (b [N,K] column-major, c bf16)."""
        if tile_count is not None and (type(tile_count) is not int or tile_count <= 0):
            raise ValueError("AscendC matmul tile_count must be a positive integer")
        attrs = {} if tile_count is None else {"tile_count": tile_count}
        td = self._ascendc_tiling(
            "matmulA5_fp8_transB", [a, b, scale_a, scale_b], [c],
            attrs=attrs,
            input_shape_overrides=kw.get("input_shape_overrides"))
        assert all(t.is_contiguous() for t in (a, b, scale_a, scale_b, c))
        return self._register_op(
            "ascendc_matmulA5_fp8_transB", [[a, b, scale_a, scale_b], [c]],
            wire_op_name=kw.pop("op_name", "matmulA5_fp8_transB"),
            tiling=kw.pop("tiling", None),
            tiling_fields={"TILE_ROWS": int(td.M)}, extra_params=attrs, **kw)

    def make_ascendc_matmul_transpose(self, a, b, y, layer_id=0,
                                      op_name="ascendc_matmul_transpose",
                                      tiling=None, tiling_options=None,
                                      configs=None):
        """AscendC strided-batched matmul (a [M,B,K], b [B,K,N], y [M,B,N])."""
        del layer_id
        td = self._ascendc_tiling("matmul_transpose", [a, b], [y])
        assert a.is_contiguous() and b.is_contiguous() and y.is_contiguous()
        return self._register_op(
            "ascendc_matmul_transpose", [[a, b], [y]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(td.M)},
            tiling_options=tiling_options, configs=configs)

    def make_ascendc_grouped_matmul_down(self, x, w, group_list, scale_a,
                                         scale_b, active_experts,
                                         expert_depend, y, expert,
                                         expert_tile_count=32, **kw):
        """AscendC W4A8 grouped matmul (down proj; Mix kernel)."""
        ios = ([x, w, group_list, scale_a, scale_b, active_experts,
                expert_depend], [y, expert])
        assert all(t.is_contiguous() for t in (
            x, w, group_list, scale_a, scale_b, active_experts,
            expert_depend, y, expert))
        attrs = {"expert_tile_count": int(expert_tile_count)}
        td = self._ascendc_tiling("tiled_grouped_matmul_down_w4a8",
                                  ios[0], ios[1], attrs=attrs,
                                  input_shape_overrides=kw.get("input_shape_overrides"))
        return self._register_op(
            "ascendc_grouped_matmul_down", [list(ios[0]), list(ios[1])],
            wire_op_name="tiled_grouped_matmul_down_w4a8",
            tiling=kw.pop("tiling", None),
            tiling_fields={"TILE_ROWS": int(td.M)},
            extra_params=attrs, **kw)

    def make_ascendc_grouped_matmul_gateup_swiglu_quant(
        self, x, w, group_list, scale_a, scale_b, active_experts,
        expert_depend, gate_up, y, y_scale, y_origin, expert,
        expert_tile_count=32, **kw,
    ):
        """AscendC fused W4A8 grouped gate/up matmul + SwiGLU + MX quant."""
        ios = ([x, w, group_list, scale_a, scale_b, active_experts,
                expert_depend], [gate_up, y, y_scale, y_origin, expert])
        assert all(t.is_contiguous() for t in (
            x, w, group_list, scale_a, scale_b, active_experts,
            expert_depend, gate_up, y, y_scale, y_origin, expert))
        attrs = {"expert_tile_count": int(expert_tile_count)}
        td = self._ascendc_tiling("tiled_grouped_matmul_gateup_swiglu_w4a8",
                                  ios[0], ios[1], attrs=attrs,
                                  input_shape_overrides=kw.get("input_shape_overrides"))
        return self._register_op(
            "ascendc_grouped_matmul_gateup_swiglu", [list(ios[0]),
                                                     list(ios[1])],
            wire_op_name="tiled_grouped_matmul_gateup_swiglu_w4a8",
            tiling=kw.pop("tiling", None),
            tiling_fields={"TILE_ROWS": int(td.M)},
            extra_params=attrs, **kw)

    def make_ascendc_matmul_rope(self, x, w, sin, cos, y, workspace,
                                 layer_id=0, op_name="ascendc_matmul_rope",
                                 tiling=None, tiling_options=None,
                                 configs=None):
        """AscendC fused matmul + RoPE (Mix kernel; workspace is the op's
        scratch slot after the output in ios)."""
        del layer_id
        td = self._ascendc_tiling("matmul_rope", [x, w, sin, cos],
                                  [y, workspace])
        assert all(t.is_contiguous() for t in (x, w, sin, cos, y, workspace))
        return self._register_op(
            "ascendc_matmul_rope", [[x, w, sin, cos], [y, workspace]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(td.bs)},
            tiling_options=tiling_options, configs=configs)


__all__ = ["AscendCMatmulBuilderMixin"]
