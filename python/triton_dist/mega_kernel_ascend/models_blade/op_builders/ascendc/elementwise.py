# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""AscendC elementwise, reduction, and tensor-construction op builders."""
from __future__ import annotations

from typing import Optional, Sequence, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ...tiling.selector import TilingOptions
    from ...tiling.types import TilingRequest


class AscendCElementwiseBuilderMixin:
    """AscendC elementwise, reduction, and tensor-construction op builders."""

    def make_ascendc_add(
        self,
        lhs: torch.Tensor,
        rhs: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        op_name: str = "ascendc_add",
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register the AscendC-route add: calls the AscendC add helper
        from dtile_ascendc_add.c310.o.
        """
        del layer_id
        assert lhs.shape == output.shape
        # Missing prebuilt ext raises loudly (see _ext_loader).
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc import (
            load_op_tiling_ext, make_ctx)
        ext = load_op_tiling_ext("add")
        ctx = make_ctx("add", [lhs, rhs], [output])
        tiling_data, _ = ext.add_tiling(ctx)
        tile_rows = int(tiling_data.blockRows)  # vendor geometry
        assert lhs.is_contiguous() and rhs.is_contiguous() and output.is_contiguous()
        return self._register_op(
            "ascendc_add",
            [[lhs, rhs], [output]],
            wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": tile_rows},
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_ascendc_abs(
        self,
        x: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "ascendc_abs",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route abs: y = |x| (abs_impl device entry)."""
        del layer_id
        assert x.shape == output.shape and x.ndim == 2
        tiling_data = self._ascendc_tiling("abs", [x], [output])
        assert x.is_contiguous() and output.is_contiguous()
        return self._register_op(
            "ascendc_abs", [[x], [output]], wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.blockRows)},
            tiling_options=tiling_options, configs=configs)

    def make_ascendc_equal(
        self,
        x: torch.Tensor,
        scalar: int,
        y: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "ascendc_equal",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route equal: y = (x == scalar), blockrt calling
        convention (equal_impl device entry). The scalar rides as the
        ``scalar_value`` attr, not a tensor ios slot.

        x is INT32 [N]; y is BOOL/U8 [N] (the position-zero mask in MTP).
        """
        del layer_id
        assert x.ndim == 1 and y.ndim == 1 and y.shape == x.shape
        assert x.dtype == torch.int32 and y.dtype == torch.uint8
        assert -(2 ** 31) <= int(scalar) <= 2 ** 31 - 1, (
            f"equal scalar {scalar} outside int32 range")
        attrs = {"scalar_value": int(scalar)}
        tiling_data = self._ascendc_tiling("equal", [x], [y], attrs=attrs)
        assert x.is_contiguous() and y.is_contiguous()
        return self._register_op(
            "ascendc_equal", [[x], [y]], wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.blockSize)},
            tiling_options=tiling_options, configs=configs,
            extra_params=attrs)

    def make_ascendc_zeros_like(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "ascendc_zeros_like",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route zeros_like (zeros_like_impl device entry).

        The vendor tiler counts INT32 words, including pairs of BF16 values,
        while the graph keeps the logical row geometry.
        """
        del layer_id
        assert x.ndim == 2 and y.shape == x.shape
        assert x.dtype in (torch.int32, torch.bfloat16) and y.dtype == x.dtype
        if x.dtype == torch.bfloat16 and x.shape[1] % 2:
            raise ValueError("AscendC BF16 zeros_like requires even row width")
        tiling_data = self._ascendc_tiling("zeros_like", [x], [y])
        assert x.is_contiguous() and y.is_contiguous()
        return self._register_op(
            "ascendc_zeros_like", [[x], [y]], wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.blockRows)},
            tiling_options=tiling_options, configs=configs)

    def make_ascendc_select_v2(
        self,
        cond: torch.Tensor,
        true_val: torch.Tensor,
        false_val: torch.Tensor,
        y: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "ascendc_select_v2",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route select: y = cond ? true_val : false_val
        (select_v2_impl device entry, row-broadcast).

        cond is 1-D BOOL/U8 [M]; true/false are [M, inner] INT32 or BF16
        (the output dtype follows true_val).
        """
        del layer_id
        assert cond.ndim == 1 and true_val.ndim == 2
        assert cond.shape[0] == true_val.shape[0], (
            f"select_v2 cond rows {cond.shape[0]} != true_val rows "
            f"{true_val.shape[0]}: the kernel tiles by cond's row count")
        assert false_val.shape == true_val.shape and y.shape == true_val.shape
        assert cond.dtype == torch.uint8
        assert true_val.dtype in (torch.int32, torch.bfloat16)
        assert false_val.dtype == true_val.dtype and y.dtype == true_val.dtype
        tiling_data = self._ascendc_tiling(
            "select_v2", [cond, true_val, false_val], [y])
        assert cond.is_contiguous() and true_val.is_contiguous()
        assert false_val.is_contiguous() and y.is_contiguous()
        return self._register_op(
            "ascendc_select_v2",
            [[cond, true_val, false_val], [y]], wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.rowBlock)},
            tiling_options=tiling_options, configs=configs)

    def make_ascendc_concat_d(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        y: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "ascendc_concat_d",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route feature-dim concat (concat_D_impl device
        entry, 2-D schema): y = cat([x1, x2], dim=-1).

        The bundle also registers a 3-D schema; the MTP wiring is 2-D
        ([X, H] + [X, H] -> [X, 2H] before eh_proj).
        """
        del layer_id
        assert x1.ndim == 2 and x2.ndim == 2 and y.ndim == 2
        assert x1.shape[0] == x2.shape[0] == y.shape[0]
        assert y.shape[1] == x1.shape[1] + x2.shape[1]
        assert x1.dtype == x2.dtype == y.dtype == torch.bfloat16, (
            f"concat_d is bf16-only (the vendor kernel instantiates "
            f"bfloat16 only), got {x1.dtype}")
        tiling_data = self._ascendc_tiling("concat_d_2d", [x1, x2], [y])
        assert x1.is_contiguous() and x2.is_contiguous() and y.is_contiguous()
        return self._register_op(
            "ascendc_concat_d", [[x1, x2], [y]], wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.blockRows)},
            tiling_options=tiling_options, configs=configs)

    def make_ascendc_arg_max_v2(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        dim: int = -1,
        keepdim: int = 0,
        layer_id: int = 0,
        op_name: str = "ascendc_arg_max_v2",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route arg-max over the last dimension
        (tiled_arg_max_v2_impl device entry): logits [batch, vocab] ->
        token_ids [batch] INT32. Only dim=-1 is supported (the kernel is
        hard-wired to the innermost dimension); dim/keepdim ride as
        attrs for op-contract completeness."""
        del layer_id
        assert x.ndim == 2 and y.ndim == 1 and y.shape[0] == x.shape[0]
        assert x.dtype in (torch.float16, torch.bfloat16, torch.float32), (
            f"ascendc_arg_max_v2 x must be fp16/bf16/fp32, got {x.dtype} "
            f"(int32 falls into the kernel's float path)")
        assert y.dtype == torch.int32
        assert dim == -1 and keepdim == 0
        attrs = {"dim": int(dim), "keepdim": int(keepdim)}
        tiling_data = self._ascendc_tiling("arg_max_v2", [x], [y],
                                           attrs=attrs)
        assert x.is_contiguous() and y.is_contiguous()
        return self._register_op(
            "ascendc_arg_max_v2", [[x], [y]], wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.batch)},
            tiling_options=tiling_options, configs=configs,
            extra_params=attrs)


__all__ = ["AscendCElementwiseBuilderMixin"]
