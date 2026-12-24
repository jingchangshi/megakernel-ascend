# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Model-agnostic quantization lowering builders for StageGraphIR passes."""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import torch

from ..frontend.manifest import (
    CheckpointManifest,
    UnsupportedCheckpointQuantError,
    WeightQuantInfo,
)
from ..ir.graph import StageGraphIR
from ..ir.ops import (
    BLADE_DYNAMIC_MX_QUANT,
    BLADE_MATMUL_COLMAJOR,
    BLADE_MATMUL_MXFP8,
    BLADE_MATMUL_MXFP8_COLMAJOR,
    BLADE_MATMUL_W4A8,
    IR_RESHAPE,
    IR_VIEW,
)
from ..ir.symbolic import DimLike
from ..tensor_meta import ParameterSpec

SUPPORTED_LINEAR_QUANT_SCHEMES = frozenset({"bf16", "w8a8_mxfp8", "w4a8_mxfp"})


class QuantLoweringContext:
    """Shared helper context used by QuantSpecializationPass and custom op hooks."""

    def __init__(
        self,
        source: StageGraphIR,
        out: StageGraphIR,
        *,
        manifest: Optional[CheckpointManifest] = None,
        mlp_plan: Optional[Mapping[str, str]] = None,
        quantized_default: bool = True,
    ) -> None:
        self.source = source
        self.out = out
        self.manifest = manifest
        self.mlp_plan: dict[str, str] = dict(mlp_plan or {})
        self.quantized_default = bool(quantized_default)
        self.params: dict[str, str] = {}
        self.tmap: dict[str, str] = {tname: tname for tname in source.inputs.values()}

    @staticmethod
    def _reject_unsupported_scheme(
        target: str,
        scheme: str,
        qinfo: Optional[WeightQuantInfo] = None,
    ) -> None:
        if scheme == "fp8_blockwise":
            detail = ""
            if qinfo is not None:
                detail = (
                    f" (weight_dtype={qinfo.weight_dtype}, scale_key={qinfo.scale_key!r}, "
                    f"scale_dtype={qinfo.scale_dtype}, group_size={qinfo.group_size})"
                )
            raise UnsupportedCheckpointQuantError(
                f"unsupported GPU blockwise FP8 quantization detected for {target!r}{detail}; "
                "Ascend backend requires E8M0 MXFP8 microscaling ('w8a8_mxfp8')"
            )
        if scheme == "int8_per_channel":
            detail = ""
            if qinfo is not None:
                detail = (
                    f" (weight_dtype={qinfo.weight_dtype}, scale_key={qinfo.scale_key!r}, "
                    f"scale_dtype={qinfo.scale_dtype})"
                )
            raise UnsupportedCheckpointQuantError(
                f"unsupported int8_per_channel quantization detected for {target!r}{detail}; "
                "no per-channel INT8 kernel route is enabled"
            )
        raise UnsupportedCheckpointQuantError(
            f"unsupported quantization scheme {scheme!r} for {target!r}"
        )

    def validate_weight_manifest(
        self,
        weight_key: str,
        *,
        allowed_schemes: frozenset[str] = SUPPORTED_LINEAR_QUANT_SCHEMES,
    ) -> Optional[WeightQuantInfo]:
        """Validate a checkpoint weight header against supported backend schemes."""
        if self.manifest is None or not self.manifest.has_tensor(weight_key):
            return None
        qinfo = self.manifest.inspect_weight_quant(weight_key)
        if qinfo is not None and qinfo.scheme not in allowed_schemes:
            self._reject_unsupported_scheme(weight_key, qinfo.scheme, qinfo)
        return qinfo

    def resolve_module_scheme(
        self,
        module_prefix: str,
        *,
        default_scheme: Optional[str] = None,
    ) -> str:
        """Resolve and validate the physical quantization scheme for a module."""
        if module_prefix in self.mlp_plan:
            scheme = self.mlp_plan[module_prefix]
            if scheme not in SUPPORTED_LINEAR_QUANT_SCHEMES:
                self._reject_unsupported_scheme(module_prefix, scheme)
            return scheme

        if self.manifest is not None and self.manifest.tensors:
            try:
                qinfo = self.manifest.inspect_module_quant(module_prefix)
            except KeyError:
                qinfo = None
            if qinfo is not None:
                if qinfo.scheme not in SUPPORTED_LINEAR_QUANT_SCHEMES:
                    self._reject_unsupported_scheme(module_prefix, qinfo.scheme, qinfo)
                self.mlp_plan[module_prefix] = qinfo.scheme
                return qinfo.scheme

        resolved = default_scheme or ("w8a8_mxfp8" if self.quantized_default else "bf16")
        if resolved not in SUPPORTED_LINEAR_QUANT_SCHEMES:
            self._reject_unsupported_scheme(module_prefix, resolved)
        return resolved

    def decl_param(
        self,
        key: str,
        shape: Sequence[int],
        dtype: torch.dtype = torch.bfloat16,
        layout: str = "plain",
    ) -> str:
        """Declare a model parameter in Phase A initialization order."""
        spec = ParameterSpec(key, tuple(int(d) for d in shape), dtype, layout)
        tensor = self.out.add_parameter(spec)
        self.params[key] = tensor.name
        return tensor.name

    def decl_const(
        self,
        key: str,
        shape: Sequence[int],
        dtype: torch.dtype,
        init_value: Any,
    ) -> str:
        """Declare an init-phase constant tensor in Phase A order."""
        tensor = self.out.add_tensor(
            f"const:{key}",
            tuple(int(d) for d in shape),
            dtype,
            role="constant",
            init_value=init_value,
            init_phase=True,
        )
        self.params[key] = tensor.name
        return tensor.name

    def decl_mxfp8(
        self,
        prefix: str,
        in_dim: int,
        out_dim: int,
        *,
        trans_b: bool,
    ) -> None:
        """Declare MXFP8 weight and E8M0 scale parameters."""
        self.validate_weight_manifest(
            f"{prefix}.weight",
            allowed_schemes=frozenset({"w8a8_mxfp8"}),
        )
        if trans_b:
            w_shape, w_layout = (int(out_dim), int(in_dim)), "plain"
        else:
            w_shape, w_layout = (int(out_dim) // 32, int(in_dim) // 16, 16, 32), "mxfp8"
        self.decl_param(f"{prefix}.weight", w_shape, torch.float8_e4m3fn, layout=w_layout)
        self.decl_param(
            f"{prefix}.weight_scale",
            (int(out_dim), (int(in_dim) + 63) // 64, 2),
            torch.uint8,
            layout="mxscale",
        )

    def decl_w4a8(self, prefix: str, in_dim: int, out_dim: int) -> None:
        """Declare single-group native W4A8 weight and E8M0 scale parameters."""
        self.validate_weight_manifest(
            f"{prefix}.weight",
            allowed_schemes=frozenset({"w4a8_mxfp"}),
        )
        if int(in_dim) % 64 or int(out_dim) % 16:
            raise ValueError("native W4A8 requires K aligned to 64 and N to 16")
        self.decl_param(
            f"{prefix}.weight",
            (1, int(in_dim) // 64, int(out_dim) // 16, 16, 32),
            torch.uint8,
            layout="reference_w4",
        )
        self.decl_param(
            f"{prefix}.weight_scale",
            (1, int(out_dim), (int(in_dim) + 63) // 64, 2),
            torch.uint8,
            layout="mxscale",
        )

    def decl_mlp_proj(
        self,
        prefix: str,
        in_dim: int,
        out_dim: int,
        scheme: str,
    ) -> None:
        """Declare BF16, MXFP8, or W4A8 projection parameters according to ``scheme``."""
        if scheme == "w8a8_mxfp8":
            self.decl_mxfp8(prefix, in_dim, out_dim, trans_b=True)
        elif scheme == "w4a8_mxfp":
            self.decl_w4a8(prefix, in_dim, out_dim)
        elif scheme == "bf16":
            self.validate_weight_manifest(
                f"{prefix}.weight",
                allowed_schemes=frozenset({"bf16"}),
            )
            self.decl_param(
                f"{prefix}.weight",
                (int(out_dim), int(in_dim)),
                torch.bfloat16,
                layout="plain",
            )
        else:
            self._reject_unsupported_scheme(prefix, scheme)

    def add_tensor(
        self,
        name_hint: str,
        shape: Sequence[DimLike],
        dtype: torch.dtype,
        **kwargs: Any,
    ) -> str:
        tname = self.out.fresh_name(name_hint)
        self.out.add_tensor(tname, shape, dtype, **kwargs)
        return tname

    def emit_view(self, src: str, dtype: torch.dtype, hint: str = "view") -> str:
        src_t = self.out.tensors[src]
        dst = self.add_tensor(
            hint,
            src_t.shape,
            dtype,
            role="view",
            view_source=src,
            view_kind="dtype_view",
        )
        self.out.add_node(IR_VIEW, (src,), (dst,), name=dst)
        return dst

    def emit_reshape(
        self,
        src: str,
        shape: Sequence[DimLike],
        hint: str = "reshape",
    ) -> str:
        src_t = self.out.tensors[src]
        dst = self.add_tensor(
            hint,
            shape,
            src_t.dtype,
            role="view",
            view_source=src,
            view_kind="reshape",
        )
        self.out.add_node(IR_RESHAPE, (src,), (dst,), name=dst)
        return dst

    def emit_dyn_mx_quant(
        self,
        x: str,
        rows_n: DimLike,
        cols_n: int,
        *,
        flatten_2d: bool = False,
        hint: str = "mxq",
    ) -> tuple[str, str]:
        y = self.add_tensor(f"{hint}_y", (rows_n, int(cols_n)), torch.float8_e4m3fn)
        s = self.add_tensor(f"{hint}_s", (rows_n, (int(cols_n) + 63) // 64, 2), torch.uint8)
        attrs: dict[str, Any] = {}
        if flatten_2d:
            attrs["flatten_2d"] = True
            attrs["in_dim"] = int(cols_n)
        self.out.add_node(
            BLADE_DYNAMIC_MX_QUANT,
            (x,),
            (y, s),
            attrs=attrs,
            name=f"{hint}.dyn_mx_quant",
        )
        return y, s

    def emit_mxfp8_proj(
        self,
        x: str,
        x_scale: str,
        prefix: str,
        rows_n: DimLike,
        in_dim: int,
        out_dim: int,
        *,
        trans_b: bool,
        tile_count: Optional[int] = None,
        pre_flatten_x: bool = True,
    ) -> str:
        out_dtype = torch.bfloat16 if trans_b else torch.float32
        y = self.add_tensor("mxfp8_out", (rows_n, int(out_dim)), out_dtype)
        op = BLADE_MATMUL_MXFP8_COLMAJOR if trans_b else BLADE_MATMUL_MXFP8
        attrs: dict[str, Any] = {
            "in_dim": int(in_dim),
            "out_dim": int(out_dim),
            "out_name": f"{prefix}.out",
            "pre_flatten_x": bool(pre_flatten_x),
        }
        if tile_count is not None:
            attrs["tile_count"] = int(tile_count)
        self.out.add_node(
            op,
            (
                x,
                self.params[f"{prefix}.weight"],
                x_scale,
                self.params[f"{prefix}.weight_scale"],
            ),
            (y,),
            attrs=attrs,
            name=prefix,
        )
        return y

    def emit_w4a8_proj(
        self,
        x: str,
        x_scale: str,
        prefix: str,
        rows_n: DimLike,
        in_dim: int,
        out_dim: int,
        *,
        pre_flatten_x: bool = True,
    ) -> str:
        y = self.add_tensor("w4a8_out", (rows_n, int(out_dim)), torch.bfloat16)
        self.out.add_node(
            BLADE_MATMUL_W4A8,
            (
                x,
                self.params[f"{prefix}.weight"],
                x_scale,
                self.params[f"{prefix}.weight_scale"],
            ),
            (y,),
            attrs={
                "in_dim": int(in_dim),
                "out_dim": int(out_dim),
                "pre_flatten_x": bool(pre_flatten_x),
            },
            name=prefix,
        )
        return y

    def emit_bf16_linear(
        self,
        x: str,
        prefix: str,
        rows_n: DimLike,
        in_dim: int,
        out_dim: int,
        *,
        tile_count: Optional[int] = None,
    ) -> str:
        y = self.add_tensor("lin_out", (rows_n, int(out_dim)), torch.bfloat16)
        attrs: dict[str, Any] = {
            "in_dim": int(in_dim),
            "out_dim": int(out_dim),
            "out_name": f"{prefix}.out",
        }
        if tile_count is not None:
            attrs["tile_count"] = int(tile_count)
        self.out.add_node(
            BLADE_MATMUL_COLMAJOR,
            (x, self.params[f"{prefix}.weight"]),
            (y,),
            attrs=attrs,
            name=prefix,
        )
        return y


__all__ = ["SUPPORTED_LINEAR_QUANT_SCHEMES", "QuantLoweringContext"]
