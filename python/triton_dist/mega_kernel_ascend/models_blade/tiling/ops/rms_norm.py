# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling policies for rms_norm."""

from dataclasses import dataclass
import torch
import math
from ..types import PackedLayout, TileFootprint, TilingContract, cdiv
from ._primitive import BoundedPrimitiveSpec, FLOAT_DTYPES, integer, real, tensors


def rms_norm_layout(x, gamma, y, rstd=None, *, stride=None, offset=0, head_dim=None, num_heads=None):
    """Resolve logical normalization rows over a contiguous backing tensor.

    Explicit stride/offset use element units, with stride between tokens.
    Head mode reads adjacent heads within each token's selected segment.
    """
    offset = integer(offset, "offset", low=0)
    if stride is not None:
        stride = integer(stride, "stride")
    if head_dim is not None:
        head_dim = integer(head_dim, "head_dim", low=0)
    if num_heads is not None:
        num_heads = integer(num_heads, "num_heads", low=0)
    if bool(head_dim) != bool(num_heads):
        raise ValueError("head_dim and num_heads must both be positive or both omitted/zero")
    if x.ndim < 1 or gamma.ndim < 1 or not x.numel() or not gamma.numel():
        raise ValueError("rms_norm requires nonempty x and gamma")
    n = integer(gamma.numel(), "normalization size")
    head_mode = bool(head_dim)
    explicit = stride is not None or offset != 0 or head_mode
    if explicit:
        if x.ndim != 2 or gamma.ndim != 1:
            raise ValueError("strided/head rms_norm requires backing x [tokens,storage_width] and gamma [N]")
        tokens = integer(x.shape[0], "token count")
        heads = num_heads if head_mode else 1
        if head_mode and n != head_dim:
            raise ValueError("gamma size must equal head_dim")
        physical_stride = x.shape[1] if stride is None else stride
        if physical_stride < heads * n:
            raise ValueError("stride must cover all normalized heads in a token")
        output_shapes = ((tokens, heads * n), (tokens, heads, n)) if head_mode else ((tokens, n),)
        rstd_shapes = ((tokens, heads), (tokens, heads, 1)) if head_mode else ((tokens, 1),)
        if tuple(y.shape) not in output_shapes:
            raise ValueError(f"rms_norm output shape must be one of {output_shapes}")
        end = offset + (tokens - 1) * physical_stride + heads * n
        if end > x.numel():
            raise ValueError("rms_norm stride/offset/head layout exceeds input storage")
        m = tokens * heads
    else:
        if gamma.ndim > x.ndim or tuple(x.shape[-gamma.ndim :]) != tuple(gamma.shape) or x.shape != y.shape:
            raise ValueError("rms_norm requires matching x/y and gamma matching the normalized trailing dimensions")
        m = math.prod(x.shape[: -gamma.ndim])
        heads, physical_stride = 1, n
        rstd_shapes = (tuple(x.shape[: -gamma.ndim]) + (1,) * gamma.ndim,)
    if rstd is not None and tuple(rstd.shape) not in rstd_shapes:
        raise ValueError(f"rstd shape must be one of {rstd_shapes}")
    return dict(
        M=integer(m, "normalization rows"),
        N=n,
        STRIDE=integer(physical_stride, "input stride"),
        OFFSET=offset,
        HEADS=heads,
    )


def _resolve_rms_norm(x, gamma, y, rstd=None, *, epsilon=1e-6, stride=None, offset=0, head_dim=None, num_heads=None):
    """Validate ports and return semantic attributes with the resolved layout."""
    d = rms_norm_layout(x, gamma, y, rstd, stride=stride, offset=offset, head_dim=head_dim, num_heads=num_heads)
    if x.dtype not in FLOAT_DTYPES or y.dtype != x.dtype or gamma.dtype != x.dtype:
        raise TypeError("rms_norm x, gamma and y require the same FP16/BF16/FP32 dtype")
    if rstd is not None and rstd.dtype != torch.float32:
        raise ValueError("rstd requires FP32")
    outputs = [y] + ([] if rstd is None else [rstd])
    # Exact address-preserving in-place normalization is safe. Packing an
    # offset/strided segment into the same backing tensor may clobber other rows.
    identity = d["OFFSET"] == 0 and d["STRIDE"] == d["HEADS"] * d["N"] and x.numel() == y.numel()
    tensors([x, gamma], outputs, inplace=(x, y) if identity else None)
    attrs = dict(
        epsilon=real(epsilon, "epsilon"),
        write_rstd=rstd is not None,
        stride=stride,
        offset=offset,
        head_dim=head_dim,
        num_heads=num_heads,
    )
    return attrs, d


def validate_rms_norm(x, gamma, y, rstd=None, *, epsilon=1e-6, stride=None, offset=0, head_dim=None, num_heads=None):
    attrs, _ = _resolve_rms_norm(
        x, gamma, y, rstd, epsilon=epsilon, stride=stride, offset=offset, head_dim=head_dim, num_heads=num_heads
    )
    return attrs


@dataclass(frozen=True)
class RMSNormSpec(BoundedPrimitiveSpec):
    def dims(self, problem):
        ins, outs, p = (problem.inputs, problem.outputs, problem.semantic_attrs)
        # Existing make_op callers may omit the new layout attributes.
        p = {"offset": 0, **p}
        if len(ins) != 2 or len(outs) not in (1, 2):
            raise ValueError("rms_norm IO arity")
        layout = dict(
            stride=p.get("stride"), offset=p.get("offset", 0), head_dim=p.get("head_dim"), num_heads=p.get("num_heads")
        )
        attrs, d = _resolve_rms_norm(
            *ins, outs[0], outs[1] if len(outs) == 2 else None, epsilon=p.get("epsilon"), **layout
        )
        if any((p.get(k) != value for k, value in attrs.items())):
            raise ValueError(f"{self.kind} semantic attributes disagree with tensor ports")
        return d

    def blocks(self, problem):
        self.dims(problem)
        return [dict(BLOCK_N=n) for n in (256, 128, 512, 1024)]

    def units(self, problem, inner):
        return self.dims(problem)["M"]

    def _ub_bytes(self, problem, inner):
        ub = inner["BLOCK_N"] * 64 + 1024
        return ub

    def _work(self, problem, selection, runtime):
        d, i = (self.dims(problem), selection.inner_block)
        logical = d["M"] * d["N"]
        executed = runtime.tilecnt * selection.tile_geometry["TILE_ROWS"] * cdiv(d["N"], i["BLOCK_N"]) * i["BLOCK_N"]
        return (logical, executed)

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        if role == "input" and index == 1:
            return TileFootprint.whole(tensor)
        a = resolved.runtime.args
        start = int(tile_id) * int(a["TILE_ROWS"])
        stop = min(int(a["M"]), start + int(a["TILE_ROWS"]))
        if stop <= start:
            return TileFootprint.from_flat_interval(tensor.shape, 0, 0)
        n, heads = int(a["N"]), int(a["HEADS"])
        if role == "input" and index == 0:
            first = int(a["OFFSET"]) + start // heads * int(a["STRIDE"]) + start % heads * n
            last = int(a["OFFSET"]) + (stop - 1) // heads * int(a["STRIDE"]) + (stop - 1) % heads * n + n
        elif role == "output" and index in (0, 1):
            width = n if index == 0 else 1
            first, last = start * width, stop * width
        else:
            return None
        return TileFootprint.from_flat_interval(tensor.shape, first, last)


RMS_NORM = RMSNormSpec(
    "rms_norm.rows",
    "rms_norm",
    TilingContract(
        PackedLayout(("M", "N", "TILE_ROWS", "STRIDE", "OFFSET", "HEADS")),
        frozenset(("BLOCK_N",)),
        frozenset(("TILE_ROWS",)),
    ),
    policy_version="rms-layout-v4",
)

TILING_SPECS = (RMS_NORM,)
