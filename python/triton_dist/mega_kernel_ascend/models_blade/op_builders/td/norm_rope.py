# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""TD normalization and rotary position embedding op builders."""
from __future__ import annotations

import math
from typing import Optional, Sequence, TYPE_CHECKING

import torch

from ...memory import storage_key
from .. import _checks

if TYPE_CHECKING:
    from ...tiling.selector import TilingOptions
    from ...tiling.types import TilingRequest


class TDNormRopeBuilderMixin:
    """TD normalization and rotary position embedding op builders."""

    def make_rms_norm(
        self,
        input: torch.Tensor,
        rms_weight: torch.Tensor,
        output: torch.Tensor,
        rms_eps: float = 1e-06,
        layer_id: int = 0,
        *,
        rstd: Optional[torch.Tensor] = None,
        stride: Optional[int] = None,
        offset: int = 0,
        head_dim: Optional[int] = None,
        num_heads: Optional[int] = None,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """FP16/BF16/FP32 RMSNorm with optional FP32 inverse RMS output.

        Dense mode: gamma matches one or more trailing dimensions of input;
        output has the input shape and rstd keeps reduced dimensions as ones.
        Explicit layout: input is a contiguous [tokens, storage_width] backing
        buffer, gamma is [N], and stride/offset are in elements. Read token t
        at offset + t*stride; stride defaults to storage_width. Output is [tokens,N].
        With positive head_dim and num_heads, read head h at an additional
        h*head_dim offset and normalize each head independently. Output may
        be [tokens,num_heads*head_dim] or [tokens,num_heads,head_dim]; rstd is
        [tokens,num_heads] or [tokens,num_heads,1]. This supports Q/K segments
        inside a fused QKV buffer without materializing a contiguous copy.
        In-place output is permitted only when the read/write address mapping
        is identical. Epsilon remains configurable, defaulting to 1e-6.
        """
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.rms_norm import validate_rms_norm

        attrs = validate_rms_norm(
            input, rms_weight, output, rstd, epsilon=rms_eps,
            stride=stride, offset=offset, head_dim=head_dim, num_heads=num_heads,
        )
        outputs = [output] + ([] if rstd is None else [rstd])
        _checks._assert_same_npu("rms_norm", [input, rms_weight, *outputs])
        return self._register_op(
            "rms_norm",
            [[input, rms_weight], outputs],
            extra_params={"layer_id": layer_id, **attrs},
            tiling=tiling,
            tiling_fields={"TILE_ROWS": TILE_ROWS},
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_add_rms_norm(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        gamma: torch.Tensor,
        y: torch.Tensor,
        x: torch.Tensor,
        rstd: torch.Tensor,
        rms_eps: float = 1e-6,
        layer_id: int = 0,
        op_name: str = "add_rms_norm",
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        BLOCK_N: Optional[int] = None,  # fixed compiled column block assertion
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Fused add + rms_norm matching Ascend `StaticOpResult<3>`.

        Outputs (must match Ascend `ops::add_rms_norm` port names/shapes):
          [0] `y`    — rms_norm(x1+x2), same shape as x1  `[M, H]`
          [1] `x`    — add result x1+x2, same shape as x1 `[M, H]`
          [2] `rstd` — `[M, 1]` (not `[M]`)
        """
        del layer_id
        assert x1.shape == x2.shape == y.shape == x.shape
        assert gamma.ndim == 1 and gamma.shape[0] == x1.shape[-1]
        assert rstd.ndim == 2 and rstd.shape[0] == x1.shape[0] and rstd.shape[1] == 1
        return self._register_op(
            "add_rms_norm",
            [[x1, x2, gamma], [y, x, rstd]],
            wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": TILE_ROWS, "BLOCK_N": BLOCK_N},
            tiling_options=tiling_options,
            configs=configs,
            extra_params={"rms_eps": rms_eps},
        )

    def make_layer_norm_v4(
        self,
        x: torch.Tensor,
        normalized_shape: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
        y: torch.Tensor,
        mean: torch.Tensor,
        rstd: torch.Tensor,
        *,
        epsilon: float = 1e-5,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        BLOCK_M: Optional[int] = None,
        BLOCK_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register contiguous 2D LayerNormV4 over x's last dimension.

        Inputs are x[M, N], normalized_shape[1] containing N, gamma[N],
        and beta[N]. Shape metadata is an immutable int32/int64 tensor on
        x's device; validation reads it on the host. Outputs are y[M, N]
        with x's dtype and FP32 mean/rstd[M, 1].

        Supported activation/affine pairs are FP32/FP32, BF16/BF16, and BF16/FP32.
        """
        assert x.ndim == 2
        M, N = x.shape
        assert normalized_shape.shape == (1,)
        assert normalized_shape.dtype in (torch.int32, torch.int64)
        assert normalized_shape.item() == N
        assert gamma.shape == beta.shape == (N,)
        assert y.shape == x.shape
        assert mean.shape == rstd.shape == (M, 1)
        assert (x.dtype, gamma.dtype) in (
            (torch.float32, torch.float32),
            (torch.bfloat16, torch.bfloat16),
            (torch.bfloat16, torch.float32),
        )
        assert y.dtype == x.dtype and beta.dtype == gamma.dtype
        assert mean.dtype == rstd.dtype == torch.float32
        return self._register_op(
            "layer_norm_v4",
            [[x, normalized_shape, gamma, beta], [y, mean, rstd]],
            tiling=tiling,
            tiling_fields={
                "TILE_ROWS": TILE_ROWS,
                "BLOCK_M": BLOCK_M,
                "BLOCK_N": BLOCK_N,
            },
            tiling_options=tiling_options,
            configs=configs,
            extra_params={"epsilon": float(epsilon)},
        )

    def make_rms_norm_rope_scatter(
        self,
        x: torch.Tensor,
        gamma: torch.Tensor,
        sin: torch.Tensor,
        cos: torch.Tensor,
        kv_cache: torch.Tensor,
        cache_index: torch.Tensor,
        kv_cache_update: torch.Tensor,
        rms_eps: float = 1e-6,
        layer_id: int = 0,
        op_name: str = "rms_norm_rope_scatter",
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Fused MLA rms_norm + rope scattered into a paged kv cache.

        ``x`` is ``[rows, kv_head + rope_head]`` fp32: the leading ``kv_head``
        columns normalize and quantize to E4M3, the trailing ``rope_head``
        columns rotate to bf16. Both halves land in the cache row that
        ``cache_index`` names, whose byte layout is ``[kv | kr | scales]``.

        The cache is updated in place, so ``kv_cache`` and ``kv_cache_update``
        must describe the same byte span and row pitch (views are allowed).
        Cache storage may be byte, FP8 E4M3, BF16 or FP32, with any leading
        slot dimensions; the last dimension is the packed row. Its regions
        always contain FP8 KV, BF16 RoPE and FP32 scales, independent of the
        storage descriptor. This op writes only the rows it scatters to.
        """
        del layer_id
        # codegen interpolates rms_eps into the generated source as a literal,
        # where a non-finite value becomes a bare nan or inf name that fails to
        # resolve; a negative one makes the norm take the square root of a
        # negative sum whenever a row is all zeros.
        assert math.isfinite(rms_eps) and rms_eps >= 0.0, (
            f"rms_eps must be finite and non-negative, got {rms_eps}")
        assert x.ndim == 2 and x.dtype == torch.float32
        assert gamma.ndim == 1 and gamma.dtype == torch.bfloat16
        rows, width = int(x.shape[0]), int(x.shape[-1])
        kv_head = int(gamma.shape[0])
        rope_head = width - kv_head
        assert rope_head > 0 and rope_head % 2 == 0, (
            f"rope width must be positive and even, got {rope_head}")
        assert sin.shape == cos.shape == (rows, rope_head)
        assert sin.dtype == cos.dtype == torch.bfloat16
        assert cache_index.shape == (rows,) and cache_index.dtype == torch.int64
        assert (
            kv_cache_update.data_ptr() == kv_cache.data_ptr()
        ), "the kv cache is updated in place; pass aliases of the same byte span"
        assert (
            kv_cache_update.numel() * kv_cache_update.element_size()
            == kv_cache.numel() * kv_cache.element_size()
        ), "cache aliases must cover the same byte span"
        assert (
            kv_cache.ndim >= 2
            and kv_cache_update.ndim >= 2
            and kv_cache.shape[-1] * kv_cache.element_size()
            == kv_cache_update.shape[-1] * kv_cache_update.element_size()
        ), "cache aliases must have the same byte row pitch"
        cache_dtypes = (
            torch.uint8,
            torch.int8,
            torch.float8_e4m3fn,
            torch.bfloat16,
            torch.float32,
        )
        assert kv_cache.dtype in cache_dtypes and kv_cache_update.dtype in cache_dtypes
        # The cache row layout is the tiling contract's business; it owns the
        # pitch capacity and alignment rules that produce D_TILE.
        assert kv_cache_update.ndim >= 2
        # The kernel takes each operand's pointer from the io table and walks
        # it as a dense row-major buffer, so a strided view would be read at
        # the wrong addresses and a tensor on another device at a host one.
        operands = (x, gamma, sin, cos, kv_cache, cache_index, kv_cache_update)
        assert all(t.is_contiguous() for t in operands), (
            "every rms_norm_rope_scatter operand must be contiguous")
        _checks._assert_same_npu("rms_norm_rope_scatter", operands)
        assert rows > 0
        return self._register_op(
            "rms_norm_rope_scatter",
            [[x, gamma, sin, cos, kv_cache, cache_index], [kv_cache_update]],
            wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={"TILE_ROWS": TILE_ROWS},
            tiling_options=tiling_options,
            configs=configs,
            extra_params={"rms_eps": rms_eps},
        )

    def make_indexer_rope(
        self, position: torch.Tensor, query: torch.Tensor, key: torch.Tensor,
        cos_sin_cache: torch.Tensor, query_out: torch.Tensor, key_out: torch.Tensor,
        *, tiling: Optional[TilingRequest] = None, TILE_ROWS: Optional[int] = None,
        BLOCK_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Interleaved RoPE on the first 64 lanes of BF16 Q/K[T,H,128].

        INT64 position[T] must lie in [0, P); cache[P,64] is [cos(32),sin(32)].
        Heads are contiguous, token rows may be padded. Outputs have matching
        shapes but may have independent row strides. Separate output storage
        is required; in-place/shared-storage outputs are not supported.
        The final 64 NoPE lanes are copied unchanged.
        """
        tensors = (position, query, key, cos_sin_cache, query_out, key_out)
        if position.dtype != torch.int64:
            raise ValueError("indexer_rope position must be int64")
        if any(t.dtype != torch.bfloat16 for t in tensors[1:]):
            raise ValueError("indexer_rope Q/K/cache/outputs must be bfloat16")
        # Make/graph construction is metadata-only: when every operand is a
        # ShapeTensor, data_ptr() is a synthetic graph identity and no NPU
        # storage is allocated or touched. Runtime capture may instead mix
        # ShapeTensor metadata (newly allocated Q/K and outputs) with real
        # NPU operands (pre-allocated positions or cache); validate only the
        # real tensors because ShapeTensor gets its device storage after
        # graph liveness planning.
        shape_only = all(getattr(t, "_shape_only", False) for t in tensors)
        real = [t for t in tensors if not getattr(t, "_shape_only", False)]
        if real:
            device = real[0].device
            if any(t.device != device for t in real[1:]):
                raise ValueError("indexer_rope tensors must share one device")
            if device.type != "npu":
                raise ValueError("indexer_rope tensors must be on NPU")

        if real and not shape_only:
            # A mixed call is only sound when every ShapeTensor input is a
            # graph-produced intermediate: _plan_io_declarations would turn a
            # producer-less ShapeTensor into an External wire address from its
            # synthetic pointer, which the kernel would then dereference.
            synthetic_inputs = [
                t for t in tensors[:4]
                if getattr(t, "_shape_only", False)
                and self._graph.find_producer(t) is None
            ]
            if synthetic_inputs:
                raise ValueError(
                    "indexer_rope cannot bind a producer-less ShapeTensor as "
                    "an external input; pass a real NPU position/cache")

        if shape_only:
            inputs = {t.data_ptr() for t in tensors[:4]}
            qstore, kstore = query_out.data_ptr(), key_out.data_ptr()
        else:
            def _storage_key(t):
                # ShapeTensor pointers are synthetic and never alias device
                # storage, so the no-alias check stays within one space.
                if getattr(t, "_shape_only", False):
                    return ("shape", t.data_ptr())
                return ("real", storage_key(t))

            inputs = {_storage_key(t) for t in tensors[:4]}
            qstore, kstore = _storage_key(query_out), _storage_key(key_out)
        if qstore in inputs or kstore in inputs or qstore == kstore:
            raise ValueError("indexer_rope requires separate output storage")
        return self._register_op(
            "indexer_rope", [[position, query, key, cos_sin_cache], [query_out, key_out]],
            tiling=tiling, tiling_fields={"TILE_ROWS": TILE_ROWS, "BLOCK_N": BLOCK_N},
            tiling_options=tiling_options, configs=configs,
        )

    def make_rms_norm_dynamic_mxfp8(
        self,
        x: torch.Tensor,
        gamma: torch.Tensor,
        y: torch.Tensor,
        y_scale: torch.Tensor,
        *,
        epsilon: float = 1e-5,
        layer_id: int = 0,
        op_name: str = "rms_norm_dynamic_mxfp8",
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        BLOCK_M: Optional[int] = None,
        BLOCK_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register FP32 RMSNorm followed by per-block MXFP8 quantization.

        ``x`` is ``[M, N]`` FP32 and ``gamma`` is ``[N]`` BF16. ``y`` is
        ``[M, N]`` FP8 E4M3, while ``y_scale`` stores flat E8M0 bytes as
        uint8 with shape ``[M, ceil(N / 32)]``.
        The tiling policy defaults compatible 2048-wide inputs to BLOCK_M=1,
        BLOCK_N=2048. Caller configs and explicit constraints take precedence.
        Codegen enables row caching only when the selected block supports it;
        no separate caching option or row-scheduling override is required.
        """
        del layer_id
        assert x.ndim == 2
        m, n = (int(extent) for extent in x.shape)
        assert m > 0 and n > 0
        assert x.dtype == torch.float32
        assert gamma.shape == (n,) and gamma.dtype == torch.bfloat16
        assert y.shape == x.shape and y.dtype == torch.float8_e4m3fn
        assert y_scale.shape == (m, (n + 31) // 32)
        assert y_scale.dtype == torch.uint8
        assert x.device == gamma.device == y.device == y_scale.device
        assert all(
            tensor.is_contiguous() for tensor in (x, gamma, y, y_scale)
        ), "rms_norm_dynamic_mxfp8 requires contiguous tensors"
        if not math.isfinite(epsilon) or epsilon < 0.0:
            raise ValueError(
                f"epsilon must be finite and non-negative, got {epsilon!r}"
            )
        if BLOCK_N is not None and BLOCK_N % 32 != 0:
            raise ValueError(
                "BLOCK_N must be a multiple of the 32-element MX block, "
                f"got BLOCK_N={BLOCK_N}"
            )
        return self._register_op(
            "rms_norm_dynamic_mxfp8",
            [[x, gamma], [y, y_scale]],
            wire_op_name=op_name,
            tiling=tiling,
            tiling_fields={
                "TILE_ROWS": TILE_ROWS,
                "BLOCK_M": BLOCK_M,
                "BLOCK_N": BLOCK_N,
            },
            tiling_options=tiling_options,
            configs=configs,
            extra_params={"epsilon": float(epsilon)},
        )


__all__ = ["TDNormRopeBuilderMixin"]
