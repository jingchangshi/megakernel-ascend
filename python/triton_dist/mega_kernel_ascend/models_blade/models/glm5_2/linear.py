# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Linear wrappers that route every implemented projection through ModelBuilder."""
from __future__ import annotations

import torch

from .graph_builder import ShapeTensor, ReferenceModelBuilder, rows, tensor
from .context import parameter


class MxFp8Linear:
    """MXFP8 projection using the registered matmul and declared checkpoint layout."""

    def __init__(self, builder: ReferenceModelBuilder, in_dim: int, out_dim: int, *,
                 prefix: str = "", trans_b: bool = False, total_tiles: int | None = None):
        self.builder, self.in_dim, self.out_dim = builder, int(in_dim), int(out_dim)
        self.prefix = prefix
        self.trans_b = bool(trans_b)
        self.total_tiles = total_tiles
        if self.trans_b:
            # The transB entry reads ordinary output-major [N,K] storage.
            weight_shape, weight_layout = (out_dim, in_dim), "plain"
        else:
            # The ordinary A5 MXFP8 entry reads NZ [N/32,K/16,16,32].
            weight_shape, weight_layout = (
                (out_dim // 32, in_dim // 16, 16, 32), "mxfp8")
        self.weight = parameter(f"{prefix}.weight", weight_shape,
                                torch.float8_e4m3fn, layout=weight_layout)
        self.weight_scale = parameter(f"{prefix}.weight_scale", (out_dim, ((in_dim + 63) // 64), 2),
                                      torch.uint8, layout="mxscale")

    def __call__(self, x: ShapeTensor, x_scale: ShapeTensor | None = None) -> ShapeTensor:
        """Register an MXFP8 matmul with the reference output contract.

        The ordinary MXFP8 kernel accumulates to FP32.  Only its transB
        variant (used by the output projection) writes BF16 directly.
        Keeping that distinction here avoids inserting model casts before
        the next quantization boundary.
        """
        flat = x.reshape(rows(x), self.in_dim)
        if flat.dtype == torch.bfloat16:
            flat, x_scale = self.builder.make_dynamic_mx_quant(flat)
        if flat.dtype != torch.float8_e4m3fn or x_scale is None:
            raise ValueError("MXFP8 projection requires FP8 input and its E8M0 scale")
        scale = x_scale.reshape(rows(x), -1)
        output_dtype = torch.bfloat16 if self.trans_b else torch.float32
        out = tensor((rows(x), self.out_dim), output_dtype, name=f"{self.prefix}.out")
        if self.trans_b:
            self.builder.make_matmul_mxfp8_colmajor(
                flat, self.weight, scale, self.weight_scale, out,
                tile_count=self.total_tiles)
        else:
            self.builder.make_matmul_mxfp8(
                flat, self.weight, scale, self.weight_scale, out)
        return out


class Linear:
    """BF16 linear wrapper for row-major matmul and column-major linear APIs."""

    def __init__(self, builder: ReferenceModelBuilder, in_dim: int, out_dim: int,
                 *, major: str = "col", prefix: str = "", total_tiles: int | None = None):
        self.builder, self.in_dim, self.out_dim = builder, int(in_dim), int(out_dim)
        self.major, self.prefix = major, prefix
        self.total_tiles = total_tiles
        shape = (in_dim, out_dim) if major == "row" else (out_dim, in_dim)
        self.weight = parameter(f"{prefix}.weight", shape, layout="kn" if major == "row" else "plain")

    def __call__(self, x: ShapeTensor) -> ShapeTensor:
        """Register the projection while preserving the logical output shape."""
        flat = x.reshape(rows(x), self.in_dim)
        out = tensor((rows(x), self.out_dim), torch.bfloat16, name=f"{self.prefix}.out")
        if self.major == "row":
            self.builder.make_matmul(flat, self.weight, out)
        else:
            self.builder.make_linear(flat, self.weight, out, tile_count=self.total_tiles)
        return out


class LmHead:
    """Vocabulary projection using the dedicated LM-head tiling contract."""

    def __init__(self, builder: ReferenceModelBuilder, hidden_size: int, vocab_size: int,
                 *, prefix="lm_head"):
        self.builder = builder
        self.weight = parameter(f"{prefix}.weight", (vocab_size, hidden_size))
        self.hidden_size, self.vocab_size = int(hidden_size), int(vocab_size)

    def __call__(self, x: ShapeTensor) -> ShapeTensor:
        """Register ``matmul_lmhead`` so TILE_N is selected analytically."""
        flat = x.reshape(rows(x), self.hidden_size)
        out = tensor((rows(x), self.vocab_size), torch.bfloat16, name="lm_head.out")
        self.builder.make_matmul_lmhead(flat, self.weight, out)
        return out


class QuantLinear:
    """Dense W4A8 projection through the single-group native implementation."""

    def __init__(self, builder: ReferenceModelBuilder, in_dim: int, out_dim: int, *, prefix=""):
        self.builder, self.in_dim, self.out_dim = builder, int(in_dim), int(out_dim)
        if in_dim % 64 or out_dim % 16:
            raise ValueError("native W4A8 requires K aligned to 64 and N to 16")
        self.weight = parameter(f"{prefix}.weight", (1, in_dim // 64, out_dim // 16, 16, 32),
                                torch.uint8, layout="reference_w4")
        self.weight_scale = parameter(f"{prefix}.weight_scale", (1, out_dim, (in_dim + 63) // 64, 2),
                                      torch.uint8, layout="mxscale")

    def __call__(self, x: ShapeTensor, x_scale: ShapeTensor | None = None) -> ShapeTensor:
        """Register a W4A8 projection through the builder adapter."""
        flat = x.reshape(rows(x), self.in_dim)
        if flat.dtype == torch.bfloat16:
            flat, x_scale = self.builder.make_dynamic_mx_quant(flat)
        if x_scale is None:
            raise ValueError("W4A8 projection requires the activation scale")
        return self.builder.make_matmul_w4a8(
            flat, self.weight, x_scale, self.weight_scale)


def mlp_projection(builder, args, prefix, in_dim, out_dim, *, total_tiles=None):
    """Select the checkpoint's BF16, W8 or W4 projection without changing FFN dimensions."""
    module = prefix.rsplit(".", 1)[0]
    scheme = (args.mlp_quantization_plan or {}).get(module, "w8a8_mxfp8" if args.quantized else "bf16")
    if scheme == "w4a8_mxfp":
        return QuantLinear(builder, in_dim, out_dim, prefix=prefix)
    if scheme == "w8a8_mxfp8":
        # The reference MLP path uses the transB MXFP8 kernel and therefore
        # produces BF16 directly; attention low-rank projections use the
        # ordinary FP32-accumulating variant above.
        return MxFp8Linear(builder, in_dim, out_dim, prefix=prefix, trans_b=True,
                          total_tiles=total_tiles)
    if scheme == "bf16":
        return Linear(builder, in_dim, out_dim, prefix=prefix)
    raise ValueError(f"unsupported MLP quantization for {module}: {scheme}")
