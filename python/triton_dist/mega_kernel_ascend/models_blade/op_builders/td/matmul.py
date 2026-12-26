# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""TD matmul, linear projection, and grouped-matmul op builders."""
from __future__ import annotations

from typing import Optional, Sequence, TYPE_CHECKING

import torch

from .. import _checks

if TYPE_CHECKING:
    from ...tiling.selector import TilingOptions
    from ...tiling.types import TilingRequest


class TDMatmulBuilderMixin:
    """TD matmul, linear projection, and grouped-matmul op builders."""

    def make_matmul(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        op_name: Optional[str] = None,
        tiling: Optional[TilingRequest] = None,
        BLOCK_SIZE_M: Optional[int] = None,   # compiled inner row block assertion
        BLOCK_SIZE_N: Optional[int] = None,   # compiled inner column block assertion
        BLOCK_SIZE_K: Optional[int] = None,   # compiled reduction step assertion
        TILE_M: Optional[int] = None,         # runtime outer row extent
        TILE_N: Optional[int] = None,         # runtime outer column extent
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        del layer_id
        assert a.ndim == 2 and b.ndim == 2 and output.ndim == 2
        assert a.shape[1] == b.shape[0]
        assert output.shape[0] == a.shape[0] and output.shape[1] == b.shape[1]
        wire_op_name = self._default_matmul_wire_name(op_name)
        return self._register_op(
            "matmulA5" if wire_op_name == "matmulA5" else "Matmul",
            [[a, b], [output]],
            wire_op_name=wire_op_name,
            tiling=tiling,
            tiling_fields={"BLOCK_SIZE_M": BLOCK_SIZE_M,
                        "BLOCK_SIZE_N": BLOCK_SIZE_N,
                        "BLOCK_SIZE_K": BLOCK_SIZE_K,
                        "TILE_M": TILE_M, "TILE_N": TILE_N},
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_matmul_colmajor(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        BLOCK_SIZE_M: Optional[int] = None,   # compiled inner row block assertion
        BLOCK_SIZE_N: Optional[int] = None,   # compiled inner column block assertion
        BLOCK_SIZE_K: Optional[int] = None,   # compiled reduction step assertion
        TILE_M: Optional[int] = None,         # runtime outer row extent
        TILE_N: Optional[int] = None,         # runtime outer column extent
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
        tile_count: Optional[int] = None,
    ) -> int:
        del layer_id
        if tile_count is not None and (type(tile_count) is not int or tile_count <= 0):
            raise ValueError("matmul_colmajor tile_count must be a positive integer")
        assert input.ndim == 2 and weight.ndim == 2 and output.ndim == 2
        M, K = input.shape
        N, wK = weight.shape
        assert K == wK and output.shape == (M, N)
        return self._register_op(
            "matmul_colmajor",
            [[input, weight], [output]],
            extra_params={"tile_count": tile_count} if tile_count is not None else {},
            wire_op_name=self._default_matmul_wire_name(),
            tiling=tiling,
            tiling_fields={"BLOCK_SIZE_M": BLOCK_SIZE_M,
                        "BLOCK_SIZE_N": BLOCK_SIZE_N,
                        "BLOCK_SIZE_K": BLOCK_SIZE_K,
                        "TILE_M": TILE_M, "TILE_N": TILE_N},
            tiling_options=tiling_options,
            configs=configs,
        )

    # Keep the old Python convenience method as a source-compatible alias;
    # the registered/operator name and generated compute are matmul_colmajor.
    def make_linear(self, *args, **kwargs) -> int:
        return self.make_matmul_colmajor(*args, **kwargs)

    def _make_fc(
        self,
        op_type: str,
        input: torch.Tensor,
        weight: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        BLOCK_SIZE_M: Optional[int] = None,   # compiled inner row block assertion
        BLOCK_SIZE_N: Optional[int] = None,   # compiled inner column block assertion
        BLOCK_SIZE_K: Optional[int] = None,   # compiled reduction step assertion
        TILE_M: Optional[int] = None,         # runtime outer row extent
        TILE_N: Optional[int] = None,         # runtime outer column extent
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        del layer_id
        assert input.ndim == 2 and weight.ndim == 2 and output.ndim == 2
        M, K = input.shape
        N, wK = weight.shape
        assert K == wK and output.shape == (M, N)
        return self._register_op(
            op_type,
            [[input, weight], [output]],
            wire_op_name=self._default_matmul_wire_name(),
            tiling=tiling,
            tiling_fields={"BLOCK_SIZE_M": BLOCK_SIZE_M,
                        "BLOCK_SIZE_N": BLOCK_SIZE_N,
                        "BLOCK_SIZE_K": BLOCK_SIZE_K,
                        "TILE_M": TILE_M, "TILE_N": TILE_N},
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_fc1(self, input, weight, output, layer_id: int = 0, **tiling_kw) -> int:
        return self._make_fc("mlp_fc1", input, weight, output, layer_id, **tiling_kw)

    def make_fc2(self, input, weight, output, layer_id: int = 0, **tiling_kw) -> int:
        return self._make_fc("mlp_fc2", input, weight, output, layer_id, **tiling_kw)

    def make_qkv_proj(self, input, weight, output, layer_id: int = 0, **tiling_kw) -> int:
        return self._make_fc("qkv_proj", input, weight, output, layer_id, **tiling_kw)

    def make_o_proj(self, input, weight, output, layer_id: int = 0, **tiling_kw) -> int:
        return self._make_fc("o_proj", input, weight, output, layer_id, **tiling_kw)

    def make_matmul_lmhead(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "matmul_lmhead",
        tiling: Optional[TilingRequest] = None,
        BLOCK_SIZE_M: Optional[int] = None,   # compiled inner row block assertion
        BLOCK_SIZE_N: Optional[int] = None,   # compiled inner column block assertion
        BLOCK_SIZE_K: Optional[int] = None,   # compiled reduction step assertion
        TILE_N: Optional[int] = None,         # runtime outer column extent
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """LM head matmul: ``A[M,K] @ B[N,K].T -> output[M,N]``.

        Matches Ascend ``ops::matmul_lmhead(normOutput, lmHeadWeight)``.
        """
        del layer_id
        assert a.ndim == 2 and b.ndim == 2 and output.ndim == 2
        M = a.shape[0]
        N = b.shape[0]
        K = b.shape[1]
        assert a.shape[1] == K
        assert output.shape == (M, N)
        assert a.dtype == b.dtype == output.dtype == torch.bfloat16
        assert a.is_contiguous() and b.is_contiguous() and output.is_contiguous()
        _checks._assert_same_npu("matmul_lmhead", (a, b, output))
        return self._register_op(
            "matmul_lmhead",
            [[a, b], [output]],
            wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"BLOCK_SIZE_M": BLOCK_SIZE_M,
                        "BLOCK_SIZE_N": BLOCK_SIZE_N,
                        "BLOCK_SIZE_K": BLOCK_SIZE_K, "TILE_N": TILE_N},
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_matmul_f32_bf16(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        BLOCK_SIZE_M: Optional[int] = None,
        BLOCK_SIZE_N: Optional[int] = None,
        BLOCK_SIZE_K: Optional[int] = None,
        TILE_M: Optional[int] = None,
        TILE_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register BF16 A[M,K] @ BF16 B[N,K].T -> FP32 C[M,N]."""
        del layer_id
        assert a.ndim == b.ndim == output.ndim == 2
        assert a.dtype == b.dtype == torch.bfloat16
        assert output.dtype == torch.float32
        assert a.shape[1] == b.shape[1]
        assert output.shape == (a.shape[0], b.shape[0])
        assert a.is_contiguous() and b.is_contiguous() and output.is_contiguous()
        _checks._assert_same_npu("matmul_f32_bf16", (a, b, output))
        return self._register_op(
            "matmul_f32_bf16",
            [[a, b], [output]],
            wire_op_name="matmul_f32_bf16",
            tiling=tiling,
            tiling_fields={
                "BLOCK_SIZE_M": BLOCK_SIZE_M,
                "BLOCK_SIZE_N": BLOCK_SIZE_N,
                "BLOCK_SIZE_K": BLOCK_SIZE_K,
                "TILE_M": TILE_M,
                "TILE_N": TILE_N,
            },
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_matmul_mxfp8(
        self,
        a: torch.Tensor,
        weight: torch.Tensor,
        a_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        BLOCK_SIZE_M: Optional[int] = None,
        BLOCK_SIZE_N: Optional[int] = None,
        BLOCK_SIZE_K: Optional[int] = None,
        TILE_M: Optional[int] = None,
        TILE_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register A[M,K] times Cube-NZ B[N/32,K/16,16,32] -> FP32."""
        del layer_id
        _checks._assert_same_npu(
            "matmul_mxfp8", (a, weight, a_scale, weight_scale, output))
        return self._register_op(
            "matmul_mxfp8",
            [[a, weight, a_scale, weight_scale], [output]],
            tiling=tiling,
            tiling_fields={
                "BLOCK_SIZE_M": BLOCK_SIZE_M,
                "BLOCK_SIZE_N": BLOCK_SIZE_N,
                "BLOCK_SIZE_K": BLOCK_SIZE_K,
                "TILE_M": TILE_M,
                "TILE_N": TILE_N,
            },
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_matmul_mxfp8_colmajor(
        self,
        a: torch.Tensor,
        weight: torch.Tensor,
        a_scale: torch.Tensor,
        weight_scale: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        BLOCK_SIZE_M: Optional[int] = None,
        BLOCK_SIZE_N: Optional[int] = None,
        BLOCK_SIZE_K: Optional[int] = None,
        TILE_M: Optional[int] = None,
        TILE_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
        tile_count: Optional[int] = None,
    ) -> int:
        """Register A[M,K] times model-side contiguous weight [N,K].T."""
        del layer_id
        if tile_count is not None and (type(tile_count) is not int or tile_count <= 0):
            raise ValueError("MXFP8 matmul tile_count must be a positive integer")
        _checks._assert_same_npu(
            "matmul_mxfp8_colmajor",
            (a, weight, a_scale, weight_scale, output),
        )
        return self._register_op(
            "matmul_mxfp8_colmajor",
            [[a, weight, a_scale, weight_scale], [output]],
            extra_params={"tile_count": tile_count},
            tiling=tiling,
            tiling_fields={
                "BLOCK_SIZE_M": BLOCK_SIZE_M,
                "BLOCK_SIZE_N": BLOCK_SIZE_N,
                "BLOCK_SIZE_K": BLOCK_SIZE_K,
                "TILE_M": TILE_M,
                "TILE_N": TILE_N,
            },
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_matmul_transpose(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        output: torch.Tensor,
        layer_id: int = 0,
        op_name: str = "matmul_transpose",
        tiling: Optional[TilingRequest] = None,
        BLOCK_SIZE_M: Optional[int] = None,   # compiled inner row block assertion
        BLOCK_SIZE_N: Optional[int] = None,   # compiled inner column block assertion
        BLOCK_SIZE_K: Optional[int] = None,   # compiled reduction step assertion
        TILE_M: Optional[int] = None,         # runtime outer row extent
        TILE_N: Optional[int] = None,         # runtime outer column extent
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register a batched matmul whose batch axis is interleaved.

        ``a`` is [M, BATCH, K] and ``output`` is [M, BATCH, N], the layout the
        Ascend C kernel reaches through strides so no data is transposed. In
        the GLM value projection M is the token count, BATCH the head count,
        K the latent width and N the value head dim.
        """
        del layer_id
        assert a.ndim == b.ndim == output.ndim == 3
        m, batch, k = a.shape
        n = b.shape[2]
        assert b.shape == (batch, k, n), (
            f"A is [M={m}, BATCH={batch}, K={k}] so B must be "
            f"[{batch}, {k}, N], got {tuple(b.shape)}")
        assert output.shape == (m, batch, n), (
            f"output must be [M={m}, BATCH={batch}, N={n}], "
            f"got {tuple(output.shape)}")
        assert a.dtype == b.dtype == output.dtype == torch.bfloat16
        assert a.is_contiguous() and b.is_contiguous() and output.is_contiguous()
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.matmul_transpose import transpose_prefetch_workers

        # Only the default grid has a known stride for cross-job prefetch.
        workers = 0
        if (tiling is None and TILE_M is None and TILE_N is None and BLOCK_SIZE_M is None
                and BLOCK_SIZE_N is None and BLOCK_SIZE_K is None and self._selection_source is None
                and "matmul_transpose" not in self._tiling_spec_overrides
                and "matmul_transpose" not in self._op_configs
                and self._effective_options(tiling_options, configs=configs).configs is None):
            cores = (self._hardware.aic_count if self._hardware else None) or 28
            workers = transpose_prefetch_workers(m, n, k, batch, cores)
        return self._register_op(
            "matmul_transpose",
            [[a, b], [output]],
            extra_params={"workers": workers},
            wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"BLOCK_SIZE_M": BLOCK_SIZE_M,
                           "BLOCK_SIZE_N": BLOCK_SIZE_N,
                           "BLOCK_SIZE_K": BLOCK_SIZE_K,
                           "TILE_M": TILE_M, "TILE_N": TILE_N},
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_matmul_rope(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        sin: torch.Tensor,
        cos: torch.Tensor,
        output: torch.Tensor,
        *,
        tiling: Optional[TilingRequest] = None,
        BLOCK_SIZE_M: Optional[int] = None,
        BLOCK_SIZE_N: Optional[int] = None,
        BLOCK_SIZE_K: Optional[int] = None,
        BLOCK_ROPE: Optional[int] = None,
        TILE_M: Optional[int] = None,
        TILE_HEADS: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register ``Y = matmul_qc(X_qc, W) || rope(X_qr)``.

        Shapes follow the Ascend-C operator exactly: X is FP32
        ``[M, H*(K+R)]``, W is ``[H, K, N]``, Sin/Cos are ``[M, R]``,
        and Y is ``[M, H, N+R]``. Vector casts Qc into a BF16 workspace
        before Cube reads it.
        The operator tiling spec owns semantic validation so this wrapper and
        the generic :meth:`make_op` entry accept and reject the same tensors.
        """
        workspace = self._allocate_tensor(
            (int(x.shape[0]), int(weight.shape[0]) * int(weight.shape[1])),
            torch.bfloat16,
            x.device,
            name="matmul_rope.qc_workspace",
        )
        return self._register_op(
            "matmul_rope",
            [[x, weight, sin, cos, workspace], [output]],
            wire_op_name="matmul_rope",
            tiling=tiling,
            tiling_fields={
                "BLOCK_SIZE_M": BLOCK_SIZE_M,
                "BLOCK_SIZE_N": BLOCK_SIZE_N,
                "BLOCK_SIZE_K": BLOCK_SIZE_K,
                "BLOCK_ROPE": BLOCK_ROPE,
                "TILE_M": TILE_M,
                "TILE_HEADS": TILE_HEADS,
            },
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_batchmatmul(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        mx_scale_a: torch.Tensor,
        mx_scale_b: torch.Tensor,
        output: torch.Tensor,
        tiling: Optional[TilingRequest] = None,
        BLOCK_SIZE_M: Optional[int] = None,
        BLOCK_SIZE_N: Optional[int] = None,
        BLOCK_SIZE_K: Optional[int] = None,
        TILE_M: Optional[int] = None,
        TILE_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register an A8W4 MX batched matmul.

        ``a`` is contiguous E4M3 ``[B,M,K]``. ``b`` is the flattened
        CATLASS Weight4BitnZ byte storage for logical ``[B,K,N]``.  MX scales
        are raw E8M0 bytes (or torch's E8M0 dtype), stored as
        ``[B,M,ceil(K/64)*2]`` and ``[B,N,ceil(K/64)*2]``.

        Vector cores unpack weights and prepare E8M0 scales in shared L1.
        Cube cores perform MX matmul with FP32 accumulation and BF16 output.
        """
        _checks._assert_same_npu(
            "batchmatmul", (a, b, mx_scale_a, mx_scale_b, output))
        op_id = self._register_op(
            "batchmatmul",
            [[a, b, mx_scale_a, mx_scale_b], [output]],
            tiling=tiling,
            tiling_fields={
                "BLOCK_SIZE_M": BLOCK_SIZE_M,
                "BLOCK_SIZE_N": BLOCK_SIZE_N,
                "BLOCK_SIZE_K": BLOCK_SIZE_K,
                "TILE_M": TILE_M,
                "TILE_N": TILE_N,
            },
            tiling_options=tiling_options,
            configs=configs,
        )
        return op_id

    def make_grouped_matmul_w4a8(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        group_list: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        active_experts: torch.Tensor,
        expert_depend: torch.Tensor,
        output: torch.Tensor,
        expert: torch.Tensor,
        *,
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """MX W4A8: E4M3 X x Weight4BitnZ E2M1 W -> BF16 Y.

        X is [M,K] or a contiguous 3D buffer flattened into rows. W is a
        raw-byte view [G,K/32,N/16,16,16] or [G,K/64,N/16,16,32].
        Both have logical FP4 shape [G,K/32,N/16,16,32]; even K is the low nibble.
        N is aligned to 16 and K to 32. E8M0 scales are stored as
        [M,ceil(K/64),2] and [G,N,ceil(K/64),2] (flattened pairs also work).
        INT64 group_list[G] holds nondecreasing cumulative endpoints, with
        the final endpoint at most the flattened X row capacity. Active experts
        are INT32 [count, expert_id...] in a [G+1] buffer, without duplicate IDs.
        Y is [flattened_X_rows,N]; inactive/trailing rows stay untouched.
        INT64 expert_depend[G] and expert[G] carry scheduler dependencies.
        Outputs must not overlap other buffers.

        Uses five uint64 args [M,N,K,numGroups,expertTileCount]. Up to 32 lanes
        process strided active-expert ordinals. Whole-buffer dependencies wait
        for all producer tasks.
        """
        return self._register_op(
            "grouped_matmul_w4a8",
            [
                [
                    x,
                    weight,
                    group_list,
                    scale_a,
                    scale_b,
                    active_experts,
                    expert_depend,
                ],
                [output, expert],
            ],
            tiling=tiling,
            tiling_options=tiling_options, configs=configs,
        )

    def make_grouped_matmul_w4a8_swiglu_quant(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        group_list: torch.Tensor,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        active_experts: torch.Tensor,
        expert_depend: torch.Tensor,
        gate_up: torch.Tensor,
        y: torch.Tensor,
        y_scale: torch.Tensor,
        y_origin: torch.Tensor,
        expert: torch.Tensor,
        *,
        weight_layout: str = "k32",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register MX W4A8 SwiGLU quantization with the AscendC tensor ports.

        ``x`` is E4M3 ``[M,K]`` or a contiguous 3D tensor flattened into
        rows. ``w`` is raw Weight4BitnZ bytes
        ``[G,K/32,N/16,16,16]`` or ``[G,K/64,N/16,16,32]``, with even K
        in the low nibble. ``weight_layout="k32"`` (default) reads physical
        16-byte NZ rows, including AscendC's K/64-shaped descriptor over
        K/32 bytes. ``weight_layout="k64"`` selects the TLA decoder for
        genuine physical K64 fractals. A reshape does not convert
        physical byte order. K and
        the complete matmul width N must be divisible by 32. Input E8M0 scales
        are ``[M,ceil(K/64),2]`` and ``[G,N,ceil(K/64),2]``; flattened
        pairs are also accepted. FP8 and E8M0 tensors may use raw byte views.

        ``gate_up`` is BF16 ``[M,N]``: the first N/2 columns form the SiLU
        gate and the second N/2 columns the up projection. SwiGLU consumes
        these BF16-rounded projections, promoted to FP32 for its arithmetic.
        ``y_origin`` is BF16 ``[M,N/2]`` and stores the SwiGLU result before
        MX32 quantization.
        ``y`` is E4M3 ``[M,N/2]`` and ``y_scale`` is E8M0
        ``[M,ceil((N/2)/64),2]`` (or flattened pairs). Each scale encodes
        the group's maximum BF16 exponent minus 8; zero groups use byte 0
        and nonfinite groups use byte 255. Unused groups in the last pair
        have scale byte 0.

        Both physical layouts use TLA. The GLM K32 N512/K6144/G256 route
        retains activations/scales in L1 and batches weight scales over K512,
        with M16/N256/K256 L1 panels and K128 L0 reductions. Other aligned
        K32 shapes use N64. Physical K64 and tail shapes use M16/N64/K128
        panels with paired-scale padding for incomplete K64 groups.
        BF16 projection staging preserves the Fixpipe and SwiGLU rounding
        boundaries. This requires the repository's matching TLA frontend.

        INT64 ``group_list[G]`` contains nondecreasing cumulative row ends
        in ``[0,M]``. INT32 ``active_experts[G+1]`` stores the active count
        followed by distinct expert IDs in ``[0,G)``. ``expert_depend`` and
        ``expert`` are INT64 ``[G]`` graph dependency placeholders;
        ``expert_depend`` also accepts the routing INT32 ``[G+1]`` active list.
        The kernel neither reads their values nor writes ``expert``. Rows belonging to
        inactive experts and trailing rows beyond the final row end are untouched.
        All tensors must be contiguous and on the same NPU; outputs must
        not overlap inputs or each other. Tiling validates metadata without
        reading device tensor values or synchronizing. Runtime arguments are
        four uint64 values ``[M,N,K,numGroups]`` with min(M,G,32) expert lanes.
        Lane i owns active-expert ordinals i + k * tilecnt, matching the
        skip-inactive callback and native down matmul.
        """
        _checks._assert_same_npu(
            "grouped_matmul_w4a8_swiglu_quant",
            (x, w, group_list, scale_a, scale_b, active_experts,
             expert_depend, gate_up, y, y_scale, y_origin, expert),
        )
        return self._register_op(
            "grouped_matmul_w4a8_swiglu_quant",
            [[x, w, group_list, scale_a, scale_b, active_experts, expert_depend],
             [gate_up, y, y_scale, y_origin, expert]],
            tiling=tiling,
            tiling_options=tiling_options,
            configs=configs,
            extra_params={"weight_layout": weight_layout},
        )

    def make_grouped_matmul_finalize_ub_w4a8(
        self, x, weight, group_list, scale_a, scale_b, active_experts, expert_depend,
        row_map, expert_ids, routing_weights, skip, down, y, *, routed_scale=1.0,
        dump_intermediates=False, pipeline_depth=2, fused_tile_n=None, fused_tile_count=None,
        tiling=None, tiling_options=None, configs=None,
    ):
        """Project expert-sorted X and reduce token-major routes in rank order.

        row_map[rank * tokens + token] indexes the expert-sorted rows.
        down receives the per-route BF16 projections only when dumping is enabled.
        Pass None or a BF16 [0,N] tensor to omit the residual.
        """
        if skip is None:
            skip = self._allocate_tensor((0, y.shape[1]), y.dtype, y.device, name="empty_skip")
        attrs = dict(routed_scale=routed_scale, dump_intermediates=int(dump_intermediates),
                     pipeline_depth=pipeline_depth)
        if fused_tile_n is not None:
            attrs["fused_tile_n"] = fused_tile_n
        if fused_tile_count is not None:
            attrs["fused_tile_count"] = fused_tile_count
        # Each physical byte describes two logical FP4 values in the wire descriptor.
        overrides = None
        if weight.ndim == 5 and x.ndim == 2:
            overrides = {1: (weight.shape[0], x.shape[1] // 32, weight.shape[2], 16, 32)}
        return self.make_op("grouped_matmul_finalize_ub_w4a8",
                            [x, weight, group_list, scale_a, scale_b, active_experts, expert_depend,
                             row_map, expert_ids, routing_weights, skip], [down, y],
                            attrs=attrs, input_shape_overrides=overrides, tiling=tiling,
                            tiling_options=tiling_options, configs=configs)

    def make_grouped_matmul_gateup_swiglu_ub_w4a8(
        self, x, weight, group_list, scale_a, scale_b, active_experts, expert_depend,
        gate_up, y, y_scale, y_origin, ready, *, dump_intermediates=False,
        pipeline_depth=2, fused_tile_n=None, fused_tile_count=None,
        tiling=None, tiling_options=None, configs=None,
    ):
        """Independent row/N workers with native UB-fused gate/up outputs.

        Y and Y_scale are always written. Gate_up and Y_origin are optional
        diagnostics and remain untouched when dump_intermediates is false.
        Ready is an ordering-only port. Packed weight descriptors may be K32
        or K64 views of the same native Weight4BitnZ byte stream.
        """
        attrs = dict(dump_intermediates=dump_intermediates, pipeline_depth=pipeline_depth)
        if fused_tile_n is not None:
            attrs["fused_tile_n"] = fused_tile_n
        if fused_tile_count is not None:
            attrs["fused_tile_count"] = fused_tile_count
        overrides = None
        if x.ndim == 2 and weight.ndim == 5:
            overrides = {1: (weight.shape[0], x.shape[1] // 32, weight.shape[2], 16, 32)}
        return self.make_op("grouped_matmul_gateup_swiglu_ub_w4a8",
            [x, weight, group_list, scale_a, scale_b, active_experts, expert_depend],
            [gate_up, y, y_scale, y_origin, ready], attrs=attrs,
            input_shape_overrides=overrides, tiling=tiling,
            tiling_options=tiling_options, configs=configs)


__all__ = ["TDMatmulBuilderMixin"]
