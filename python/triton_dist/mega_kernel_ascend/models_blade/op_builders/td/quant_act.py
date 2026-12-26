# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""TD quantization and activation op builders."""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence, TYPE_CHECKING

import torch

from .. import _checks

if TYPE_CHECKING:
    from ...tiling.selector import TilingOptions
    from ...tiling.types import TilingRequest


class TDQuantActBuilderMixin:
    """TD quantization and activation op builders."""

    def make_dynamic_quant_v2(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        scale: torch.Tensor,
        offset: torch.Tensor,
        *,
        is_symmetrical: bool = False,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        BLOCK_M: Optional[int] = None,
        BLOCK_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register BF16 [M, N] to FP8 E4M3FN row quantization.

        All three outputs are required, including FP32 offset in symmetric
        mode. y has shape [M, N]; scale and offset have shape [M].
        This call registers an operation and validates its metadata on the CPU;
        it does not run quantization. Blade NPU execution is validated separately
        in milestone 5.
        TILE_ROWS controls how many complete rows are assigned to a Blade tile;
        BLOCK_N controls the column chunk size used within each row.
        """
        if type(is_symmetrical) not in (bool, int) or is_symmetrical not in (0, 1):
            raise ValueError("is_symmetrical must be bool or integer 0/1")
        op_type = "dynamic_quant_v2"
        # Leave explicit row windows and user-supplied search spaces intact.
        if (not is_symmetrical and x.ndim == 2 and x.shape[1] == 128
                and tiling is None and TILE_ROWS is None and BLOCK_M is None and BLOCK_N is None
                and self._selection_source is None and op_type not in self._tiling_spec_overrides
                and op_type not in self._op_configs
                and self._effective_options(tiling_options, configs=configs).configs is None):
            op_type = "dynamic_quant_v2_indexer"
        return self._register_op(
            op_type,
            [[x], [y, scale, offset]],
            extra_params={"is_symmetrical": bool(is_symmetrical)},
            tiling=tiling,
            tiling_fields={
                "TILE_ROWS": TILE_ROWS,
                "BLOCK_M": BLOCK_M,
                "BLOCK_N": BLOCK_N,
            },
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_dynamic_mx_quant(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        scale: torch.Tensor,
        *,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        BLOCK_M: Optional[int] = None,
        BLOCK_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register contiguous 2D dynamic MX quant over x's last dimension.

        Inputs are x[M, N] bf16. Outputs are y[M, N] fp8 e4m3 and the E8M0
        scale[M, S, 2] uint8 with S = ceil(N / 64) (one byte per 32-element
        block, pair-packed to an even-aligned row of 2*S bytes).
        """
        assert x.ndim == 2
        M, N = x.shape
        assert x.dtype == torch.bfloat16
        # Any N (matching the AscendC tiling, any colNum): S = ceil(N/64),
        # an odd 32-block count leaves one 0 pad byte in the 2*S-byte
        # pair-packed scale row, written by the kernel.
        s_dim = (N + 63) // 64
        assert y.shape == x.shape and y.dtype == torch.float8_e4m3fn
        assert scale.dtype == torch.uint8 and scale.shape == (M, s_dim, 2)
        # The kernel addresses x/y with rows * N + cols and scale with
        # rows * 2*S + blk, so all three tensors must be contiguous.
        assert x.is_contiguous() and y.is_contiguous() and scale.is_contiguous(), (
            "dynamic_mx_quant requires contiguous x, y and scale")
        assert x.device == y.device == scale.device, (
            f"x, y and scale must be on the same device, "
            f"got {x.device}, {y.device} and {scale.device}")
        return self._register_op(
            "dynamic_mx_quant",
            [[x], [y, scale]],
            tiling=tiling,
            tiling_fields={
                "TILE_ROWS": TILE_ROWS,
                "BLOCK_M": BLOCK_M,
                "BLOCK_N": BLOCK_N,
            },
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_dynamic_mx_quant_3d(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        scale: torch.Tensor,
        *,
        tiling: Optional[TilingRequest] = None,
        TILE_EXPERTS: Optional[int] = None,
        BLOCK_M: Optional[int] = None,
        BLOCK_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register 3D dynamic MX quant over x[E, M, K]'s last dimension.

        Outputs are y[E, M, K] fp8 e4m3 and scale[E, M, S, 2] uint8 E8M0 with
        S = ceil(K / 64); block b of each row writes byte b of the 2*S-byte
        scale row. Default tiling covers one whole expert per tile.
        """
        assert x.ndim == 3
        e, m, k = x.shape
        assert x.dtype == torch.bfloat16
        # Same as the 2D op: any K, S = ceil(K/64); an odd 32-block count
        # leaves one 0 pad byte in the [E, M, S, 2] scale row.
        s = (k + 63) // 64
        assert y.shape == x.shape and y.dtype == torch.float8_e4m3fn
        assert scale.dtype == torch.uint8 and scale.shape == (e, m, s, 2)
        # The kernel addresses x/y with rows * K + cols and scale with
        # rows * 2*S + blk, so all three tensors must be contiguous.
        assert x.is_contiguous() and y.is_contiguous() and scale.is_contiguous(), (
            "dynamic_mx_quant_3d requires contiguous x, y and scale")
        assert x.device == y.device == scale.device, (
            f"x, y and scale must be on the same device, "
            f"got {x.device}, {y.device} and {scale.device}")
        return self._register_op(
            "dynamic_mx_quant_3d",
            [[x], [y, scale]],
            tiling=tiling,
            tiling_fields={
                "TILE_EXPERTS": TILE_EXPERTS,
                "BLOCK_M": BLOCK_M,
                "BLOCK_N": BLOCK_N,
            },
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_silu_mul_up(
        self,
        fc1_out,
        act_out,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        del layer_id
        assert fc1_out.ndim == 2 and act_out.ndim == 2
        M, N = fc1_out.shape
        assert act_out.shape[0] == M and act_out.shape[1] * 2 == N
        return self._register_op(
            "silu_mul_up",
            [[fc1_out], [act_out]],
            tiling=tiling,
            tiling_fields={"TILE_ROWS": TILE_ROWS},
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_swiglu(
        self,
        input: torch.Tensor,
        output: torch.Tensor,
        group_list: Optional[torch.Tensor] = None,
        layer_id: int = 0,
        *,
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Dense FP32 SiLU(gate)*up then one output cast.

        Optional int32 group_list is accepted but does not change the rows
        computed, matching the supplied AscendC implementation.
        """
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.swiglu import validate_swiglu

        attrs = validate_swiglu(input, group_list, output)
        inputs = [input] + ([] if group_list is None else [group_list])
        _checks._assert_same_npu("swiglu", [*inputs, output])
        return self._register_op(
            "swiglu",
            [inputs, [output]],
            extra_params={"layer_id": layer_id, **attrs},
            tiling=tiling,
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_swiglu_group_quant(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        y_scale: torch.Tensor,
        y_origin: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
        group_list: Optional[torch.Tensor] = None,
        expert_depend: Optional[torch.Tensor] = None,
        expert: Optional[torch.Tensor] = None,
        clamp_limit: float = 0.0,
        quant_mode: int = 1,
        write_origin: bool = True,
        layer_id: int = 0,
        op_name: str = "swiglu_group_quant",
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        # InnerBlock pin; otherwise the spec takes the AscendC tiling
        # window when it can derive one and falls back to 512.
        BLOCK_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
        *,
        expert_tile_count: Optional[int] = None,
    ) -> int:
        """Fused SwiGLU + microscaling group quant matching Ascend
        `ops::swiglu_group_quant` (quant_mode=1).

        Inputs/outputs (must match the Ascend op ports):
          ``x``       — ``[M, 2*N]`` bf16, each row split into ``[gate | up]``
          ``y``       — ``[M, N]``, FP8-E4M3 bytes (any 1-byte dtype)
          ``y_scale`` — FP8-E8M0 scale bits (``torch.float8_e8m0fnu``; any
                        1-byte dtype such as ``uint8`` also works since the
                        kernel writes raw bytes), so a byte ``b`` means the
                        group scale ``2 ** (b - 127)``. Logical layout is
                        ``[M, ceil(N/32)]`` row-major; for widths divisible
                        by 64 the Ascend schema uses ``[M, N // 64, 2]``.
                        The multi-dim row stride
                        must be exactly ``ceil(N/32)`` elements (a flat
                        buffer must hold exactly ``M * ceil(N/32)`` bytes)
                        because the kernel writes flat with that stride
          ``y_origin``— ``[M, N]`` bf16, the pre-quant SwiGLU result
                        (left untouched when ``write_origin=False``, matching
                        the C++ kernel's ``outputOrigin=false`` instantiation)
          ``weight``  — optional ``[M]`` fp32 per-row (topk) multiplier
                        (dense entry only)
          ``group_list`` — optional int64[G] cumulative expert row
                        boundaries (``[group_list[t-1], group_list[t])``
                        rows for expert ``t``, with a zero initial boundary).
                        Supplying it selects the GROUPED expert-lane entry
                        the MoE layer uses: the vendor's ``expertTileCount``
                        (``min(expert_tile_count, G)``, request defaults to 32)
                        tiles stripe the non-empty experts. Inputs become
                        ``[x, group_list, expert_depend]``, outputs gain
                        ``expert`` (a graph dependency), and
                        ``TILE_ROWS``/``weight`` do not apply.
          ``expert_depend`` — int64[G] graph dependency input (required
                        with ``group_list``). The kernel does not read it.
          ``expert``  — int64[G] graph dependency output. Like AscendC,
                        the kernel does not write its contents.

        The quantization first rounds the fp32 SwiGLU result (after the
        optional weight) to bf16 -- ``y_origin`` is that value -- and each
        32-element group then quantizes from it: the E8M0 scale byte is the
        group's maximum bf16 exponent field minus 8 (i.e.
        ``floor(log2(amax)) - 8 + 127``), with byte 0 for all-zero/subnormal
        groups and 255 for non-finite groups. The scaled product is rounded
        through bf16 again and saturates at +/-448 before casting to E4M3.
        Non-finite groups have a zero E4M3 payload in the grouped entry and
        a NaN payload in the dense entry.
        """
        del layer_id
        if quant_mode != 1:
            raise NotImplementedError(
                f"swiglu_group_quant blade compute implements quant_mode=1 only, "
                f"got quant_mode={quant_mode}")
        assert x.ndim == 2 and x.shape[1] % 2 == 0
        m, half = int(x.shape[0]), int(x.shape[1]) // 2
        assert x.dtype == torch.bfloat16 and y_origin.dtype == torch.bfloat16
        assert y.shape == (m, half) and y_origin.shape == (m, half)
        # The kernel writes one E8M0 byte per 32-column group with a
        # FIXED flat row stride of ceil(N/32), so the buffer's per-row
        # element count must equal it exactly (a flat buffer must hold
        # exactly m * ceil(N/32)). A looser length bound would let the
        # AscendC pair layout pass when N % 64 is in [1, 32] even though
        # its row stride 2*ceil(N/64) is wider, silently mis-placing every
        # scale row after the first.
        scale_col = (half + 31) // 32
        if y_scale.ndim >= 2:
            assert int(y_scale.shape[0]) == m, (
                f"y_scale must have {m} rows, got {tuple(y_scale.shape)}")
            per_row = 1
            for dim in tuple(y_scale.shape)[1:]:
                per_row *= int(dim)
            if per_row != scale_col:
                raise ValueError(
                    f"y_scale row stride {per_row} != ceil(N/32)="
                    f"{scale_col}; the kernel writes the scale bytes with "
                    f"that fixed flat row stride")
        else:
            assert y_scale.numel() == m * scale_col, (
                f"y_scale needs exactly {m * scale_col} E8M0 bytes, got "
                f"{y_scale.numel()}")
        assert weight is None or (
            weight.shape == (m,) and weight.dtype == torch.float32)
        if BLOCK_N is not None and BLOCK_N % 32 != 0:
            raise ValueError(
                f"BLOCK_N must be a multiple of the 32-element quant group, "
                f"got BLOCK_N={BLOCK_N}")
        if not math.isfinite(clamp_limit):
            raise ValueError(
                f"clamp_limit must be finite, got {clamp_limit!r}")
        if group_list is not None:
            # Grouped (expert-lane) entry mirroring the AscendC route:
            # inputs [x, group_list, expert_depend] -> outputs
            # [y, y_scale, y_origin, expert].
            if weight is not None:
                raise ValueError(
                    "swiglu_group_quant grouped entry has no per-row weight")
            if clamp_limit != 0.0 or not write_origin:
                raise ValueError("AscendC grouped SwiGLU writes y_origin and has no clamp")
            if y.element_size() != 1 or y_scale.element_size() != 1:
                raise ValueError("swiglu_group_quant grouped y and y_scale must use byte dtypes")
            if not all(t.is_contiguous() for t in (x, y, y_scale, y_origin, group_list)):
                raise ValueError("swiglu_group_quant grouped tensors must be contiguous")
            if expert_depend is None or expert is None:
                raise ValueError(
                    "swiglu_group_quant grouped entry needs expert_depend "
                    "and expert dependency tensors")
            if TILE_ROWS is not None:
                raise ValueError(
                    "swiglu_group_quant grouped entry stripes the expert "
                    "lanes; TILE_ROWS does not apply")
            if group_list.ndim != 1 or group_list.dtype != torch.int64:
                raise ValueError("group_list must be a 1-D int64 tensor")
            lanes = int(group_list.numel())
            if lanes <= 0:
                raise ValueError("group_list must not be empty")
            for name, flag in (("expert_depend", expert_depend),
                               ("expert", expert)):
                if (flag.dtype != torch.int64 or tuple(flag.shape) != (lanes,)
                        or not flag.is_contiguous()):
                    raise ValueError(
                        f"{name} must be int64[{lanes}], got "
                        f"{flag.dtype}{tuple(flag.shape)}")
            return self._register_op(
                "swiglu_group_quant_grouped",
                [[x, group_list, expert_depend],
                 [y, y_scale, y_origin, expert]],
                wire_op_name=op_name,
                tiling=tiling,
                tiling_fields={"BLOCK_N": BLOCK_N},
                tiling_options=tiling_options,
                configs=configs,
                extra_params={"expert_tile_count": (32 if expert_tile_count is None
                                                    else int(expert_tile_count))},
            )
        if expert_tile_count is not None:
            raise ValueError("expert_tile_count requires group_list")
        inputs = [x] if weight is None else [x, weight]
        return self._register_op(
            "swiglu_group_quant",
            [inputs, [y, y_scale, y_origin]],
            wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": TILE_ROWS, "BLOCK_N": BLOCK_N},
            tiling_options=tiling_options,
            configs=configs,
            extra_params={"clamp_limit": float(clamp_limit),
                          "quant_mode": int(quant_mode),
                          "write_origin": bool(write_origin)},
        )


__all__ = ["TDQuantActBuilderMixin"]
