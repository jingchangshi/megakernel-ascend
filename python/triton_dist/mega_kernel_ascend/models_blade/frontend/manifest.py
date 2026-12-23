# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Zero-payload safetensors header manifest and per-module quantization inference."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import struct
from typing import Any, Mapping, Optional

import torch


@dataclass(frozen=True)
class TensorHeaderInfo:
    """Metadata read solely from safetensors binary headers without loading payloads."""

    name: str
    shape: tuple[int, ...]
    dtype_str: str
    shard: str
    source_name: str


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


def _dtype_str_to_quant_scheme(dtype_str: str) -> str:
    upper = dtype_str.upper()
    if upper in ("BF16", "F16", "F32", "BFLOAT16", "FLOAT16", "FLOAT32"):
        return "bf16"
    if upper in ("F8_E4M3", "FLOAT8_E4M3FN"):
        return "w8a8_mxfp8"
    if upper in ("U8", "I8", "UINT8", "INT8"):
        return "w4a8_mxfp"
    raise ValueError(f"unsupported checkpoint weight dtype: {dtype_str!r}")


def _torch_dtype_to_str(dtype: torch.dtype) -> str:
    if dtype == torch.bfloat16:
        return "BF16"
    if dtype == torch.float16:
        return "F16"
    if dtype == torch.float32:
        return "F32"
    if dtype == torch.float8_e4m3fn:
        return "F8_E4M3"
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

    def infer_weight_quant(self, weight_key: str) -> Optional[str]:
        info = self.tensors.get(weight_key)
        if info is None:
            return None
        return _dtype_str_to_quant_scheme(info.dtype_str)

    def infer_module_quant(self, module_prefix: str) -> str:
        """Infer quantization scheme ('bf16', 'w8a8_mxfp8', 'w4a8_mxfp') for a module."""
        direct = self.infer_weight_quant(f"{module_prefix}.weight")
        if direct is not None:
            return direct
        schemes: list[str] = []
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
            scheme = self.infer_weight_quant(candidate)
            if scheme is not None:
                schemes.append(scheme)
        if not schemes:
            raise KeyError(f"unable to infer quantization scheme for module {module_prefix!r}")
        if len(set(schemes)) > 1:
            raise ValueError(
                f"mixed quantization schemes under module {module_prefix!r}: {sorted(set(schemes))}"
            )
        return schemes[0]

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


__all__ = ["TensorHeaderInfo", "CheckpointManifest"]
