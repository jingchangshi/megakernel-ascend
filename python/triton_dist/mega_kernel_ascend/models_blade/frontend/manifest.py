# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Zero-payload safetensors header manifest and joint (weight, scale) quantization inference."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
from typing import Any, Mapping, Optional

import torch

_FLOAT_DTYPES = frozenset({"BF16", "F16", "F32", "BFLOAT16", "FLOAT16", "FLOAT32"})
_FP8_DTYPES = frozenset({"F8_E4M3", "FLOAT8_E4M3FN"})
_BYTE_DTYPES = frozenset({"U8", "I8", "UINT8", "INT8"})
_MX_SCALE_DTYPES = frozenset({"U8", "I8", "UINT8", "INT8", "F8_E8M0", "FLOAT8_E8M0FNU"})


class CheckpointFormatError(ValueError):
    """Raised when a checkpoint header violates weight/scale structural contracts."""


class UnsupportedCheckpointQuantError(CheckpointFormatError):
    """Raised when a detected checkpoint quantization format lacks backend support."""


@dataclass(frozen=True)
class TensorHeaderInfo:
    """Metadata read solely from safetensors binary headers without loading payloads."""

    name: str
    shape: tuple[int, ...]
    dtype_str: str
    shard: str
    source_name: str


@dataclass(frozen=True)
class WeightQuantInfo:
    """Jointly inferred quantization descriptor for a checkpoint weight tensor."""

    scheme: str
    weight_dtype: str
    scale_key: Optional[str] = None
    scale_dtype: Optional[str] = None
    group_size: Optional[tuple[int, ...]] = None


def _read_safetensors_header(path: Path) -> dict[str, Any]:
    """Read only the leading JSON header of a safetensors shard."""
    with path.open("rb") as stream:
        raw_len = stream.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"truncated safetensors header length: {path}")
        header_len = struct.unpack("<Q", raw_len)[0]
        header_bytes = stream.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"truncated safetensors header JSON: {path}")
    return json.loads(header_bytes.decode("utf-8"))


def _torch_dtype_to_str(dtype: torch.dtype) -> str:
    if dtype == torch.bfloat16:
        return "BF16"
    if dtype == torch.float16:
        return "F16"
    if dtype == torch.float32:
        return "F32"
    if dtype == torch.float8_e4m3fn:
        return "F8_E4M3"
    if hasattr(torch, "float8_e8m0fnu") and dtype == torch.float8_e8m0fnu:
        return "F8_E8M0"
    if dtype == torch.uint8:
        return "U8"
    if dtype == torch.int8:
        return "I8"
    return str(dtype).split(".")[-1].upper()


def _resolve_template_name(key: str, templates: Mapping[str, str]) -> str:
    if templates and key.startswith("model.layers."):
        parts = key.split(".", 3)
        if len(parts) == 4 and parts[2] in templates:
            return f"model.layers.{templates[parts[2]]}.{parts[3]}"
    return key


def _candidate_scale_keys(weight_key: str) -> tuple[str, ...]:
    if weight_key.endswith(".weight"):
        stem = weight_key[:-7]
        return (f"{stem}.weight_scale", f"{stem}.weight_scale_inv")
    if weight_key.endswith(".w13_weight"):
        stem = weight_key[:-11]
        return (f"{stem}.w13_weight_scale", f"{stem}.w13_weight_scale_inv")
    if weight_key.endswith(".w2_weight"):
        stem = weight_key[:-10]
        return (f"{stem}.w2_weight_scale", f"{stem}.w2_weight_scale_inv")
    return (f"{weight_key}_scale", f"{weight_key}_scale_inv")


def _extract_weight_layout(
    w_info: TensorHeaderInfo,
    *,
    is_packed_fp4: bool,
) -> tuple[int, int, int]:
    """Return ``(batch_dims, out_n, logical_k)`` for raw or pre-packed weights."""
    shape = w_info.shape
    ndim = len(shape)
    if ndim == 2:
        n_dim, k_raw = shape
        return 0, n_dim, (k_raw * 2 if is_packed_fp4 else k_raw)
    if ndim == 3:
        _, n_dim, k_raw = shape
        return 1, n_dim, (k_raw * 2 if is_packed_fp4 else k_raw)
    if ndim == 4 and shape[2] == 16 and shape[3] == 32 and not is_packed_fp4:
        # Pre-packed MXFP8 NZ [N/32, K/16, 16, 32]
        return 0, shape[0] * 32, shape[1] * 16
    if ndim == 5 and shape[3] == 16 and shape[4] == 32 and is_packed_fp4:
        # Pre-packed W4A8 [G, K/64, N/16, 16, 32]
        return 1, shape[2] * 16, shape[1] * 64
    raise CheckpointFormatError(
        f"unsupported weight tensor rank/shape for {w_info.name!r}: shape={shape}"
    )


def _matches_mx_scale_bytes(row_scale_bytes: int, k_logical: int) -> bool:
    ceil_k32 = (k_logical + 31) // 32
    ceil_k64_x2 = 2 * ((k_logical + 63) // 64)
    allowed = {ceil_k32, ceil_k64_x2}
    if ceil_k32 > 1:
        allowed.add(ceil_k32 - 1)
    if ceil_k64_x2 > 1:
        allowed.add(ceil_k64_x2 - 1)
    return row_scale_bytes in allowed


def _extract_mx_row_scale_bytes(
    w_info: TensorHeaderInfo,
    s_info: TensorHeaderInfo,
    batch_dims: int,
    n_dim: int,
) -> int:
    s_shape = s_info.shape
    if len(s_shape) < batch_dims + 2:
        raise CheckpointFormatError(
            f"microscaling scale {s_info.name!r} has invalid rank for weight "
            f"{w_info.name!r}: weight_shape={w_info.shape}, scale_shape={s_shape}"
        )
    if batch_dims == 1 and w_info.shape[0] != s_shape[0]:
        raise CheckpointFormatError(
            f"microscaling scale {s_info.name!r} group dimension mismatch for "
            f"{w_info.name!r}: {s_shape[0]} != {w_info.shape[0]}"
        )
    if s_shape[batch_dims] != n_dim:
        raise CheckpointFormatError(
            f"microscaling scale {s_info.name!r} row count mismatch for "
            f"{w_info.name!r}: {s_shape[batch_dims]} != {n_dim}"
        )
    return int(math.prod(s_shape[batch_dims + 1:]))


class CheckpointManifest:
    """Read-only structural inventory of a HuggingFace safetensors checkpoint."""

    INDEX_FILE = "model.safetensors.index.json"

    def __init__(
        self,
        *,
        model_dir: Optional[Path],
        config: Mapping[str, Any],
        tensors: Mapping[str, TensorHeaderInfo],
        templates: Optional[Mapping[str, str]] = None,
    ) -> None:
        self.model_dir = model_dir
        self.config = dict(config)
        self.tensors: dict[str, TensorHeaderInfo] = dict(tensors)
        self.templates: dict[str, str] = dict(templates or {})

    @classmethod
    def from_dir(
        cls,
        model_dir: str | Path,
        *,
        layers_override: Optional[int] = None,
    ) -> "CheckpointManifest":
        """Scan config.json and safetensors headers without reading tensor bytes."""
        root = Path(model_dir)
        if not root.is_dir():
            raise ValueError(f"checkpoint directory does not exist: {root}")
        config_path = root / "config.json"
        if not config_path.is_file():
            raise FileNotFoundError(f"missing config.json in {root}")
        config = json.loads(config_path.read_text(encoding="utf-8"))

        index_path = root / cls.INDEX_FILE
        tensors: dict[str, TensorHeaderInfo] = {}
        templates: dict[str, str] = {}
        layer_limit = int(layers_override) if layers_override is not None else None

        def _within_layer_limit(key: str) -> bool:
            if layer_limit is None or not key.startswith("model.layers."):
                return True
            parts = key.split(".", 3)
            if len(parts) >= 3 and parts[2].isdigit():
                return int(parts[2]) < layer_limit
            return True

        if index_path.is_file():
            index = json.loads(index_path.read_text(encoding="utf-8"))
            templates = dict(index.get("metadata", {}).get("random_layer_templates", {}))
            weight_map = index.get("weight_map", {})
            if not weight_map:
                raise ValueError(f"weight index has no weight_map: {index_path}")
            by_shard: dict[str, list[str]] = {}
            for key, shard_name in weight_map.items():
                if _within_layer_limit(key):
                    by_shard.setdefault(shard_name, []).append(key)
            for shard_name, keys in sorted(by_shard.items()):
                shard_path = root / shard_name
                if not shard_path.is_file():
                    raise FileNotFoundError(f"checkpoint shard not found: {shard_path}")
                header = _read_safetensors_header(shard_path)
                for key in keys:
                    src = _resolve_template_name(key, templates)
                    meta = header.get(src)
                    if meta is None:
                        raise KeyError(
                            f"tensor {src!r} (for {key!r}) missing in shard header {shard_name}"
                        )
                    tensors[key] = TensorHeaderInfo(
                        name=key,
                        shape=tuple(int(d) for d in meta["shape"]),
                        dtype_str=str(meta["dtype"]),
                        shard=shard_name,
                        source_name=src,
                    )
        else:
            shards = sorted(root.glob("model-*.safetensors"))
            single = root / "model.safetensors"
            if single.is_file() and single not in shards:
                shards.append(single)
            if not shards:
                shards = sorted(root.glob("*.safetensors"))
            if not shards:
                raise RuntimeError(f"no safetensors files found in {root}")
            for shard_path in shards:
                header = _read_safetensors_header(shard_path)
                for key, meta in header.items():
                    if key == "__metadata__" or not _within_layer_limit(key):
                        continue
                    tensors[key] = TensorHeaderInfo(
                        name=key,
                        shape=tuple(int(d) for d in meta["shape"]),
                        dtype_str=str(meta["dtype"]),
                        shard=shard_path.name,
                        source_name=key,
                    )

        return cls(model_dir=root, config=config, tensors=tensors, templates=templates)

    @classmethod
    def from_weights(
        cls,
        weights: Mapping[str, torch.Tensor],
        *,
        config: Optional[Mapping[str, Any]] = None,
    ) -> "CheckpointManifest":
        """Build a manifest from an already loaded weight dictionary."""
        tensors = {
            name: TensorHeaderInfo(
                name=name,
                shape=tuple(int(d) for d in value.shape),
                dtype_str=_torch_dtype_to_str(value.dtype),
                shard="<in-memory>",
                source_name=name,
            )
            for name, value in weights.items()
            if isinstance(value, torch.Tensor)
        }
        return cls(model_dir=None, config=config or {}, tensors=tensors)

    def has_tensor(self, name: str) -> bool:
        return name in self.tensors

    def tensor_info(self, name: str) -> Optional[TensorHeaderInfo]:
        return self.tensors.get(name)

    def _find_companion_scale(
        self, weight_key: str,
    ) -> tuple[Optional[str], Optional[TensorHeaderInfo]]:
        for candidate in _candidate_scale_keys(weight_key):
            info = self.tensors.get(candidate)
            if info is not None:
                return candidate, info
        return None, None

    def inspect_weight_quant(self, weight_key: str) -> Optional[WeightQuantInfo]:
        """Jointly inspect a weight tensor and its companion scale tensor."""
        w_info = self.tensors.get(weight_key)
        if w_info is None:
            return None
        w_dtype = w_info.dtype_str.upper()
        scale_key, s_info = self._find_companion_scale(weight_key)

        if w_dtype in _FLOAT_DTYPES:
            if s_info is not None:
                raise CheckpointFormatError(
                    f"ambiguous float weight {weight_key!r} (dtype={w_dtype}) has "
                    f"unexpected companion scale {scale_key!r} (dtype={s_info.dtype_str})"
                )
            return WeightQuantInfo(
                scheme="bf16",
                weight_dtype=w_dtype,
                scale_key=None,
                scale_dtype=None,
                group_size=None,
            )

        if w_dtype in _FP8_DTYPES:
            if s_info is None or scale_key is None:
                raise CheckpointFormatError(
                    f"missing companion weight_scale for FP8 weight {weight_key!r}"
                )
            s_dtype = s_info.dtype_str.upper()
            batch_dims, n_dim, k_dim = _extract_weight_layout(w_info, is_packed_fp4=False)
            if s_dtype in _MX_SCALE_DTYPES:
                row_bytes = _extract_mx_row_scale_bytes(w_info, s_info, batch_dims, n_dim)
                if not _matches_mx_scale_bytes(row_bytes, k_dim):
                    raise CheckpointFormatError(
                        f"FP8 weight {weight_key!r} (N={n_dim}, K={k_dim}) scale "
                        f"{scale_key!r} row bytes={row_bytes} does not match MXFP8 "
                        f"microscaling contract"
                    )
                return WeightQuantInfo(
                    scheme="w8a8_mxfp8",
                    weight_dtype=w_dtype,
                    scale_key=scale_key,
                    scale_dtype=s_dtype,
                    group_size=(1, 32),
                )
            if s_dtype in _FLOAT_DTYPES:
                s_shape = s_info.shape
                if len(s_shape) != batch_dims + 2:
                    raise CheckpointFormatError(
                        f"FP8 weight {weight_key!r} float scale {scale_key!r} has "
                        f"unsupported shape {s_shape} for blockwise quantization"
                    )
                s_n, s_k = s_shape[batch_dims], s_shape[batch_dims + 1]
                if s_n <= 0 or s_k <= 0 or s_n > n_dim or s_k > k_dim:
                    raise CheckpointFormatError(
                        f"FP8 weight {weight_key!r} float scale {scale_key!r} shape "
                        f"{s_shape} exceeds weight bounds ({n_dim}, {k_dim})"
                    )
                block_n = (n_dim + s_n - 1) // s_n
                block_k = (k_dim + s_k - 1) // s_k
                return WeightQuantInfo(
                    scheme="fp8_blockwise",
                    weight_dtype=w_dtype,
                    scale_key=scale_key,
                    scale_dtype=s_dtype,
                    group_size=(block_n, block_k),
                )
            raise CheckpointFormatError(
                f"FP8 weight {weight_key!r} has unsupported scale dtype {s_dtype!r} "
                f"at {scale_key!r}"
            )

        if w_dtype in _BYTE_DTYPES:
            if s_info is None or scale_key is None:
                raise CheckpointFormatError(
                    f"missing companion weight_scale for quantized weight "
                    f"{weight_key!r} (dtype={w_dtype})"
                )
            s_dtype = s_info.dtype_str.upper()
            if s_dtype in _MX_SCALE_DTYPES:
                batch_dims, n_dim, k_logical = _extract_weight_layout(
                    w_info, is_packed_fp4=True,
                )
                row_bytes = _extract_mx_row_scale_bytes(w_info, s_info, batch_dims, n_dim)
                if not _matches_mx_scale_bytes(row_bytes, k_logical):
                    raise CheckpointFormatError(
                        f"packed FP4 weight {weight_key!r} (N={n_dim}, logical_K={k_logical}) "
                        f"scale {scale_key!r} row bytes={row_bytes} does not match W4A8 "
                        f"microscaling contract"
                    )
                return WeightQuantInfo(
                    scheme="w4a8_mxfp",
                    weight_dtype=w_dtype,
                    scale_key=scale_key,
                    scale_dtype=s_dtype,
                    group_size=(1, 32),
                )
            if s_dtype in _FLOAT_DTYPES:
                batch_dims, n_dim, k_raw = _extract_weight_layout(
                    w_info, is_packed_fp4=False,
                )
                s_shape = s_info.shape
                valid_1d = (
                    len(s_shape) == batch_dims + 1 and s_shape[batch_dims] == n_dim
                )
                valid_2d = (
                    len(s_shape) == batch_dims + 2
                    and s_shape[batch_dims] == n_dim
                    and s_shape[batch_dims + 1] == 1
                )
                if not (valid_1d or valid_2d):
                    raise CheckpointFormatError(
                        f"int8 weight {weight_key!r} float scale {scale_key!r} shape "
                        f"{s_shape} does not match per-channel ([N] or [N, 1]) contract"
                    )
                return WeightQuantInfo(
                    scheme="int8_per_channel",
                    weight_dtype=w_dtype,
                    scale_key=scale_key,
                    scale_dtype=s_dtype,
                    group_size=(1, k_raw),
                )
            raise CheckpointFormatError(
                f"quantized weight {weight_key!r} ({w_dtype}) has unsupported scale "
                f"dtype {s_dtype!r} at {scale_key!r}"
            )

        raise CheckpointFormatError(
            f"unsupported checkpoint weight dtype {w_dtype!r} for {weight_key!r}"
        )

    def infer_weight_quant(self, weight_key: str) -> Optional[str]:
        info = self.inspect_weight_quant(weight_key)
        return info.scheme if info is not None else None

    def inspect_module_quant(self, module_prefix: str) -> WeightQuantInfo:
        """Jointly infer quantization metadata for a logical module prefix."""
        direct = self.inspect_weight_quant(f"{module_prefix}.weight")
        if direct is not None:
            return direct
        infos: list[WeightQuantInfo] = []
        for candidate in (
            f"{module_prefix}.gate_up_proj.weight",
            f"{module_prefix}.gate_proj.weight",
            f"{module_prefix}.up_proj.weight",
            f"{module_prefix}.down_proj.weight",
            f"{module_prefix}.w13_weight",
            f"{module_prefix}.w2_weight",
            f"{module_prefix}.0.gate_proj.weight",
            f"{module_prefix}.0.down_proj.weight",
        ):
            qinfo = self.inspect_weight_quant(candidate)
            if qinfo is not None:
                infos.append(qinfo)
        if not infos:
            raise KeyError(f"unable to infer quantization scheme for module {module_prefix!r}")
        schemes = {item.scheme for item in infos}
        if len(schemes) > 1:
            raise CheckpointFormatError(
                f"mixed quantization schemes under module {module_prefix!r}: {sorted(schemes)}"
            )
        return infos[0]

    def infer_module_quant(self, module_prefix: str) -> str:
        """Infer quantization scheme string for a logical module prefix."""
        return self.inspect_module_quant(module_prefix).scheme

    def infer_mlp_quantization_plan(
        self,
        num_layers: int,
        first_k_dense_replace: int,
    ) -> dict[str, str]:
        """Infer dense and shared-expert MLP quantization map across layers."""
        plan: dict[str, str] = {}
        for layer in range(num_layers):
            is_moe = layer >= first_k_dense_replace
            module = f"model.layers.{layer}.mlp" + (".shared_experts" if is_moe else "")
            plan[module] = self.infer_module_quant(module)
        return plan

    def has_any_quantized_weights(self) -> bool:
        for name, info in self.tensors.items():
            if name.endswith(".weight_scale") or name.endswith(".weight_scale_inv"):
                return True
            if info.dtype_str.upper() in ("F8_E4M3", "U8", "I8"):
                return True
        return False


__all__ = [
    "CheckpointFormatError",
    "UnsupportedCheckpointQuantError",
    "TensorHeaderInfo",
    "WeightQuantInfo",
    "CheckpointManifest",
]
