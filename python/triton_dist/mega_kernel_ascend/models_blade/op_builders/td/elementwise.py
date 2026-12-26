# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""TD elementwise, reduction, and tensor-construction op builders."""
from __future__ import annotations

from typing import Optional, Sequence, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ...tiling.selector import TilingOptions
    from ...tiling.types import TilingRequest


class TDElementwiseBuilderMixin:
    """TD elementwise, reduction, and tensor-construction op builders."""

    def make_add(
        self,
        lhs: torch.Tensor,
        rhs: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        op_name: str = "add",  # OpGraph wire name for this node
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        del layer_id
        assert lhs.shape == rhs.shape == output.shape
        return self._register_op(
            "add",
            [[lhs, rhs], [output]],
            wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": TILE_ROWS},
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_shared_for_add(
        self,
        lhs: torch.Tensor,
        shared: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        BLOCK_M: Optional[int] = None,
        BLOCK_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Add a shared/persistent operand: output = lhs + shared.

        Same BF16 row-tiled math as ``make_add``. ``shared`` is marked Persistent
        and has a whole-tensor tile footprint so every tile depends on the full
        shared buffer (shared-expert or residual).
        """
        del layer_id
        assert lhs.shape == shared.shape == output.shape
        assert lhs.dtype == shared.dtype == output.dtype == torch.bfloat16
        # Kernel addresses lhs/shared/output as rows * N + cols, so all three
        # must be contiguous and on the same device.
        assert (
            lhs.is_contiguous() and shared.is_contiguous() and output.is_contiguous()
        ), "shared_for_add requires contiguous lhs, shared and output"
        assert lhs.device == shared.device == output.device, (
            f"lhs, shared and output must be on the same device, "
            f"got {lhs.device}, {shared.device} and {output.device}"
        )
        return self._register_op(
            "shared_for_add",
            [[lhs, shared], [output]],
            tiling=tiling,
            tiling_fields={
                "TILE_ROWS": TILE_ROWS,
                "BLOCK_M": BLOCK_M,
                "BLOCK_N": BLOCK_N,
            },
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_add_1d(
        self,
        lhs: torch.Tensor,
        rhs: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        TILE_N: Optional[int] = None,  # runtime outer column-tile width
        op_name: str = "add",
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register the elementwise implementation tiled over the last dimension."""
        del layer_id
        assert lhs.shape == rhs.shape == output.shape
        return self._register_op(
            "add_1d",
            [[lhs, rhs], [output]],
            wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_N": TILE_N},
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_equal_scalar_1d(
        self,
        lhs: torch.Tensor,
        output: torch.Tensor,
        scalar_value: int,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        BLOCK_SIZE: Optional[int] = None,  # runtime per-tile contiguous span
        op_name: str = "equal_scalar",
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register scalar equality (aclnnGeScalar "==" branch). ``lhs`` must
        be INT32 or INT64; ``output`` must be torch.int8 holding a 0/1 mask (one byte
        per element). ``scalar_value`` rides the runtime args data path --
        packed by the equal.1d spec (int64 scalarValue, int32 numElement, blockSize,
        numCore) from extra_params -- instead of being inlined by codegen.

        Multi-core split dispatches one tile per contiguous
        blockSize-element block: numCore = min(N, maxCore) with a
        hardware-derived core budget, blockSize = ceil(N / numCore)
        (ragged tails included)."""
        del layer_id
        assert lhs.shape == output.shape
        assert lhs.dtype in (torch.int32, torch.int64)
        assert output.dtype == torch.int8
        assert lhs.is_contiguous() and output.is_contiguous()
        assert lhs.device == output.device, (
            f"lhs and output must be on the same device, "
            f"got {lhs.device} and {output.device}")
        # scalar_value rides the int64 runtime-args data path; reject
        # out-of-range values here instead of at struct.pack time.
        if not -(2**63) <= int(scalar_value) <= 2**63 - 1:
            raise ValueError(
                f"scalar_value {scalar_value} does not fit the int64 runtime "
                "args; expected [-2**63, 2**63 - 1]"
            )
        return self._register_op(
            "equal_scalar_1d",
            [[lhs], [output]],
            wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"BLOCK_SIZE": BLOCK_SIZE},
            tiling_options=tiling_options,
            configs=configs,
            extra_params={"scalar_value": int(scalar_value)},
        )

    def make_abs(
        self,
        input: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
    ) -> int:
        """Register row-tiled abs for contiguous INT32 or FLOAT32 tensors."""
        del layer_id
        assert input.shape == output.shape
        assert input.dtype == output.dtype
        assert input.dtype in (torch.int32, torch.float32)
        assert input.ndim in (1, 2)
        assert input.is_contiguous() and output.is_contiguous()
        if input.ndim == 1:
            input = input.reshape(1, -1)
            output = output.reshape(1, -1)
        return self._register_op(
            "abs",
            [[input], [output]],
            tiling=tiling,
            tiling_fields={"TILE_ROWS": TILE_ROWS},
        )

    def make_zeros_like(
        self,
        input: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        op_name: str = "zeros_like",  # OpGraph wire name for this node
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register a zero fill shaped like ``input``.

        ``input`` is retained for compatibility with the Ascend C ZerosLike
        ABI, which takes x for shape and dtype only and never reads it.
        """
        del layer_id
        assert input.shape == output.shape
        assert input.ndim == output.ndim == 2
        assert input.dtype == output.dtype and input.dtype in (torch.int32, torch.bfloat16)
        assert output.device.type == "npu", (
            "zeros_like output must be on an NPU, "
            f"got {output.device}")
        # The compute addresses the output as ``rows * N + cols``, so a
        # non-contiguous view of the same shape would be written at the wrong
        # offsets. ``input`` carries shape and dtype only and is never loaded,
        # so its layout does not have to be contiguous.
        assert output.is_contiguous()
        assert output.numel() > 0
        return self._register_op(
            "zeros_like",
            [[input], [output]],
            wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": TILE_ROWS},
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_concat_d(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
    ) -> int:
        """Register BF16 concatenation along the last dimension."""
        del layer_id
        assert x1.ndim == x2.ndim == output.ndim == 2
        assert x1.dtype == x2.dtype == output.dtype == torch.bfloat16
        assert x1.shape[0] == x2.shape[0]
        assert output.shape == (x1.shape[0], x1.shape[1] + x2.shape[1])
        assert x1.is_contiguous() and x2.is_contiguous() and output.is_contiguous()
        return self._register_op(
            "concat_d",
            [[x1, x2], [output]],
            wire_op_name="ConcatD",
            tiling=tiling,
            tiling_fields={"TILE_ROWS": TILE_ROWS},
        )

    def make_select_v2(
        self,
        cond: torch.Tensor,
        true_val: torch.Tensor,
        false_val: torch.Tensor,
        output: torch.Tensor,
        *,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        BLOCK_M: Optional[int] = None,
        BLOCK_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Select whole rows: output[i, j] = cond[i] ? true_val[i, j] : false_val[i, j].

        Cond[M] is BOOL/UINT8; values and output[M, N] are BF16/INT32.
        """
        return self._register_op(
            "select_v2",
            [[cond, true_val, false_val], [output]],
            tiling=tiling,
            tiling_fields={
                "TILE_ROWS": TILE_ROWS,
                "BLOCK_M": BLOCK_M,
                "BLOCK_N": BLOCK_N,
            },
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_cumsum(
        self,
        input: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        BLOCK_N: Optional[int] = None,
        TILE_ROWS: Optional[int] = None,
        dim: int = -1,
    ) -> int:
        """Register inclusive cumsum along the contiguous last dimension."""
        del layer_id
        assert input.shape == output.shape
        assert input.dtype == output.dtype
        assert input.dtype in (torch.int32, torch.int64)
        assert input.ndim >= 1
        assert dim in (-1, input.ndim - 1), "Blade cumsum supports only dim=-1"
        assert input.is_contiguous() and output.is_contiguous()
        return self._register_op(
            "cumsum",
            [[input], [output]],
            wire_op_name="Cumsum",
            tiling=tiling,
            tiling_fields={"BLOCK_N": BLOCK_N, "TILE_ROWS": TILE_ROWS},
        )

    def make_arg_max_v2(
        self,
        logits: torch.Tensor,
        workspace: torch.Tensor,
        token_ids: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        BLOCK_N: Optional[int] = None,
        TILE_ROWS: Optional[int] = None,
    ) -> int:
        """Register GLM-style logits argmax over the last dimension.

        ``workspace`` is retained for ABI compatibility with the Ascend C
        ArgMaxV2 kernel. The Blade implementation assigns one complete batch
        row to each tile and therefore does not consume workspace contents.
        """
        del layer_id
        assert logits.ndim == 2
        if logits.shape[1] == 0:
            raise ValueError("arg_max_v2 requires a non-empty vocabulary dimension")
        assert logits.dtype in (torch.float16, torch.bfloat16, torch.float32)
        assert workspace.is_contiguous()
        assert token_ids.shape == (logits.shape[0],)
        assert token_ids.dtype == torch.int32
        assert logits.is_contiguous() and token_ids.is_contiguous()
        token_ids_view = token_ids.reshape(-1, 1)
        return self._register_op(
            "arg_max_v2",
            [[logits, workspace], [token_ids_view]],
            wire_op_name="ArgMaxV2",
            tiling=tiling,
            tiling_fields={"BLOCK_N": BLOCK_N, "TILE_ROWS": TILE_ROWS},
        )


__all__ = ["TDElementwiseBuilderMixin"]
