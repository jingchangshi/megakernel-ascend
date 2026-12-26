# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Catalog dispatch, composite graph helpers, and unsupported op stubs."""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..tiling.selector import TilingOptions
    from ..tiling.types import TilingRequest


class CommonOpBuilderMixin:
    """Catalog dispatch, composite graph helpers, and unsupported op stubs."""

    def make_op(
        self,
        op_type: str,
        inputs: Sequence[torch.Tensor],
        outputs: Sequence[torch.Tensor],
        *,
        attrs: Optional[Dict[str, Any]] = None,
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
        input_shape_overrides=None,
    ) -> int:
        """Register any catalog-backed op through the common build path.

        input_shape_overrides maps input positions to logical shapes for this
        use. Physical tensors, allocation sizes, dtype and addresses stay intact.
        The registered kernel's port/dtype/layout contract still applies.
        """
        if op_type == "matmul_rope" and len(inputs) == 4:
            x, weight = inputs[0], inputs[1]
            workspace = self._allocate_tensor(
                (int(x.shape[0]), int(weight.shape[0]) * int(weight.shape[1])),
                torch.bfloat16,
                getattr(x, "device", None),
                name="matmul_rope.qc_workspace",
            )
            inputs = tuple(inputs) + (workspace,)
        return self._register_op(
            op_type,
            [list(inputs), list(outputs)],
            tiling=tiling,
            tiling_options=tiling_options,
            configs=configs,
            extra_params=dict(attrs or {}),
            input_shape_overrides=input_shape_overrides,
        )

    def build_lm_head(
        self,
        mlp_output: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        y: torch.Tensor,
        x: torch.Tensor,
        rstd: torch.Tensor,
        logits: torch.Tensor,
        *,
        ranks: int = 1,
        rms_eps: float = 1e-6,
    ) -> tuple[int, int]:
        """Register Ascend-shaped final_norm + lm_head subgraph (ranks==1).

        ``add_rms_norm`` exports Ascend ``StaticOpResult<3>`` as ``y``, ``x``,
        ``rstd`` (non-empty shapes). ``matmul_lmhead`` consumes ``y``
        (= ``outputs[0]``). AllGather for ``ranks>1`` stays on Ascend after merge.
        """
        if ranks != 1:
            raise NotImplementedError(
                "blade OpGraph export for lm_head AllGather (ranks>1) is not ready"
            )
        id0 = self.make_add_rms_norm(
            mlp_output, residual, norm_weight, y, x, rstd, rms_eps=rms_eps
        )
        id1 = self.make_matmul_lmhead(y, lm_head_weight, logits)
        return id0, id1

    def make_flash_decode(self, *args, **kwargs):
        return self._unsupported("flash_decode")

    def make_qkv_pack_flash_attn(self, *args, **kwargs):
        return self._unsupported("qkv_pack_flash_attn")

    def make_flash_attn(self, *args, **kwargs):
        return self._unsupported("flash_attn")

    def make_qk_norm_rope_update_kvcache(self, *args, **kwargs):
        return self._unsupported("qk_norm_rope_update_kvcache")

    def make_qkv_pack_qk_norm_rope_split_v(self, *args, **kwargs):
        return self._unsupported("qkv_pack_qk_norm_rope_split_v")

    def make_barrier_all_intra_node(self, *args, **kwargs):
        return self._unsupported("barrier_all_intra_node")

    def make_prefetch(self, *args, **kwargs):
        return self._unsupported("prefetch")


__all__ = ["CommonOpBuilderMixin"]
