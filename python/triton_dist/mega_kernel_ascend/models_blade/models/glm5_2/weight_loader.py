# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""GLM5.2 checkpoint discovery and weight-dictionary preparation.

The loader intentionally stops at logical checkpoint tensors. Device-specific
FRACTAL_NZ/W4A8 conversion is applied later by ``RuntimeContext`` from the
operator's ``ParameterSpec``; the loader must not make shape-only construction
depend on a device layout. MoE gate/up tensors are fused into the grouped-
projection key convention used by the model wrappers.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any, Mapping, Optional

from .model_args import ModelArgsGLM5


class WeightLoader:
    """Load HuggingFace safetensors shards and prepare logical GLM5.2 weights."""

    INDEX_FILE = "model.safetensors.index.json"

    def __init__(self, model_args: ModelArgsGLM5, model_dir: str | Path, *, include_mtp=False):
        """Select the target layers and optional next-token prediction weights."""
        self.model_args = model_args
        self.model_dir = Path(model_dir)
        self.include_mtp = include_mtp

    @staticmethod
    def _expert_range(num_experts: int, ep_size: int, ep_rank: int):
        if ep_size < 1 or not 0 <= ep_rank < ep_size:
            raise ValueError("invalid EP size/rank")
        if num_experts % ep_size:
            raise ValueError("routed experts must divide EP size")
        local = num_experts // ep_size
        start = ep_rank * local
        return start, start + local

    @staticmethod
    def _is_local_expert_key(key: str, start: int, stop: int) -> bool:
        marker = ".mlp.experts."
        if marker not in key:
            return True
        rest = key.split(marker, 1)[1]
        expert, dot, _ = rest.partition(".")
        if dot and expert.isdigit():
            return start <= int(expert) < stop
        return True

    def _shard_names(self) -> list[Path]:
        """Resolve index-listed shards or deterministic glob-discovered shards."""
        if not self.model_dir.is_dir():
            raise ValueError(f"model directory does not exist: {self.model_dir}")
        index_path = self.model_dir / self.INDEX_FILE
        if index_path.exists():
            index = json.loads(index_path.read_text(encoding="utf-8"))
            names = sorted(set(index.get("weight_map", {}).values()))
            if not names:
                raise ValueError(f"weight index has no weight_map: {index_path}")
            paths = [self.model_dir / name for name in names]
        else:
            paths = sorted(self.model_dir.glob("model-*.safetensors"))
            single = self.model_dir / "model.safetensors"
            if single.exists() and single not in paths:
                paths.append(single)
        missing = [path for path in paths if not path.exists()]
        if missing:
            raise FileNotFoundError(
                "checkpoint shard(s) not found: " + ", ".join(map(str, missing)))
        if not paths:
            raise RuntimeError(
                f"no safetensors files found in {self.model_dir}; expected "
                "model.safetensors or model-*.safetensors")
        return paths

    def _load_raw(self, *, tp_size=1, tp_rank=0,
                  ep_size=1, ep_rank=0) -> dict[str, Any]:
        """Read selected tensors without materializing unrelated checkpoint layers."""
        try:
            from safetensors import safe_open
        except ImportError as exc:
            raise RuntimeError("safetensors is required to load GLM5.2 weights") from exc
        expert_start, expert_stop = self._expert_range(
            self.model_args.n_routed_experts, ep_size, ep_rank)
        limit = self.model_args.num_hidden_layers + (self.model_args.num_nextn_predict_layers if self.include_mtp else 0)
        index_path = self.model_dir / self.INDEX_FILE
        if index_path.exists():
            index = json.loads(index_path.read_text(encoding="utf-8"))
            templates = index.get("metadata", {}).get("random_layer_templates", {})
            result: dict[str, Any] = {}
            selected = [key for key in index.get("weight_map", {})
                        if (not key.startswith("model.layers.")
                            or int(key.split(".")[2]) < limit)
                        and (ep_size == 1 or self._is_local_expert_key(
                            key, expert_start, expert_stop))]
            by_shard: dict[str, list[str]] = {}
            for key in selected:
                by_shard.setdefault(index["weight_map"][key], []).append(key)
            for shard_name, keys in sorted(by_shard.items()):
                with safe_open(str(self.model_dir / shard_name), framework="pt", device="cpu") as shard:
                    for key in keys:
                        source = key
                        if key.startswith("model.layers."):
                            _, _, layer, suffix = key.split(".", 3)
                            source = f"model.layers.{templates.get(layer, layer)}.{suffix}"
                        if tp_size == 1 or not (".mlp.experts." in key or ".mlp.shared_experts." in key):
                            value = shard.get_tensor(source)
                            result[key] = value.clone() if source != key else value
                            continue
                        view = shard.get_slice(source)
                        shape = view.get_shape()
                        if ".gate_proj." in key or ".up_proj." in key:
                            gate_scale = key.replace(".up_proj.", ".gate_proj.")
                            scale_without_gate = (".up_proj." in key and key.endswith("weight_scale")
                                                  and gate_scale not in index["weight_map"])
                            if scale_without_gate:
                                part = shape[0] // tp_size
                                start = tp_rank * part
                                result[key] = view[start:start + part]
                            else:
                                part = 2 * shape[0] // tp_size
                                offset = 0 if ".gate_proj." in key else shape[0]
                                start = max(0, tp_rank * part - offset)
                                end = max(start, min(shape[0], (tp_rank + 1) * part - offset))
                                result[key] = view[start:end]
                        else:
                            part = shape[1] // tp_size
                            start = tp_rank * part
                            result[key] = view[:, start:start + part]
                        if source != key:
                            result[key] = result[key].clone()
            return result
        result: dict[str, Any] = {}
        for path in self._shard_names():
            with safe_open(str(path), framework="pt", device="cpu") as shard:
                for key in shard.keys():
                    if key.startswith("model.layers.") and int(key.split(".")[2]) >= limit:
                        continue
                    if ep_size != 1 and not self._is_local_expert_key(
                            key, expert_start, expert_stop):
                        continue
                    result[key] = shard.get_tensor(key)
        return result

    def load(self, *, device: str = "cpu", fuse_moe: bool = True,
             tp_size: int = 1, tp_rank: int = 0,
             ep_size: int = 1, ep_rank: int = 0) -> dict[str, Any]:
        """Load weights and optionally fuse routed MoE gate/up projections.

        ``device`` is applied after loading.  ``fuse_moe=True`` changes only
        logical keys and concatenates tensors; it does not perform NPU format
        casts or padding.
        """
        self._expert_range(self.model_args.n_routed_experts, ep_size, ep_rank)
        if ep_size > 1 and tp_size > 1:
            raise NotImplementedError("EP expert parallelism requires TP1")
        if tp_size > 1 and not (self.model_dir / self.INDEX_FILE).is_file():
            raise ValueError("TP>1 rank-local loading requires model.safetensors.index.json")
        if (tp_size, tp_rank) != (self.model_args.tp_size, self.model_args.tp_rank):
            raise ValueError("loader TP size/rank must match model_args")
        raw = self._load_raw(tp_size=tp_size, tp_rank=tp_rank,
                             ep_size=ep_size, ep_rank=ep_rank)
        if ep_size > 1:
            self._slice_pre_fused_experts(raw, ep_size, ep_rank)
        if tp_size > 1:
            # Expert tensors were sliced by safetensors above. Apply the
            # ordinary column/row-parallel rules to every remaining tensor.
            sliced, ordinary = {}, {}
            for key, value in raw.items():
                target = sliced if (".mlp.experts." in key or
                                    ".mlp.shared_experts." in key) else ordinary
                target[key] = value
            raw = {**sliced, **shard_weights(ordinary, self.model_args)}
        selected = {
            key: value for key, value in raw.items()
            if not key.startswith("model.layers.") or any(
                key.startswith(f"model.layers.{layer_id}.")
                for layer_id in range(self.model_args.num_hidden_layers)
            )
        }
        result = dict(raw) if self.include_mtp else selected
        if fuse_moe:
            self._fuse_moe(result, raw, device="cpu",
                           ep_size=ep_size, ep_rank=ep_rank)
        normalize_projection_keys(result, self.model_args, include_mtp=self.include_mtp)
        if tp_size > 1:
            import torch
            # A checkpoint may already contain a fused dense gate_up tensor.
            # Keep the TP contract explicit after canonicalization: the fused
            # output axis is split independently per gate/up half, and the
            # down projection is split on its input axis.  This guard also
            # protects against a loader ordering change that would otherwise
            # leave a full tensor in a rank-local runtime.
            for layer_id in range(self.model_args.num_hidden_layers):
                if layer_id >= self.model_args.first_k_dense_replace:
                    continue
                prefix = f"model.layers.{layer_id}.mlp."
                weight_key = prefix + "gate_up_proj.weight"
                if weight_key not in result:
                    continue
                value = result[weight_key]
                width = self.model_args.intermediate_size
                expected = self.model_args.hidden_size * width * 2
                full_elements = expected if value.dtype not in (torch.uint8, torch.int8) else expected // 2
                if value.numel() == full_elements:
                    names = ("gate_up_proj.weight", "gate_up_proj.weight_scale",
                             "down_proj.weight", "down_proj.weight_scale")
                    subset = {prefix + name: result[prefix + name]
                              for name in names if prefix + name in result}
                    result.update(shard_weights(subset, self.model_args))
        return {key: self._to_device(value, device) for key, value in result.items()}

    @staticmethod
    def _to_device(value: Any, device: str) -> Any:
        """Move tensor-like values while leaving non-tensor metadata untouched."""
        return value.to(device) if device != "cpu" and hasattr(value, "to") else value

    def _slice_pre_fused_experts(self, weights: dict[str, Any],
                                 ep_size: int, ep_rank: int) -> None:
        """Slice already fused checkpoint expert stacks to the local EP range."""
        num_experts = self.model_args.n_routed_experts
        start, stop = self._expert_range(num_experts, ep_size, ep_rank)
        if stop - start == num_experts:
            return
        limit = self.model_args.num_hidden_layers + (
            self.model_args.num_nextn_predict_layers if self.include_mtp else 0)
        for layer_id in range(limit):
            prefix = f"model.layers.{layer_id}.mlp.experts."
            for suffix in ("up_proj.weight", "up_proj.weight_scale",
                           "down_proj.weight", "down_proj.weight_scale",
                           "w13_weight", "w13_weight_scale",
                           "w2_weight", "w2_weight_scale"):
                key = prefix + suffix
                value = weights.get(key)
                if value is None or getattr(value, "ndim", 0) == 0:
                    continue
                if int(value.shape[0]) != num_experts:
                    continue
                weights[key] = value[start:stop].contiguous()

    def _fuse_moe(self, result: dict[str, Any], raw: Mapping[str, Any],
                  *, device: str, ep_size: int = 1, ep_rank: int = 0) -> None:
        """Fuse per-expert gate/up/down keys into grouped-projection tensors."""
        import torch
        start, stop = self._expert_range(
            self.model_args.n_routed_experts, ep_size, ep_rank)

        # Index the original keys once, including optional tensors under each expert.
        keys_by_layer = defaultdict(list)
        expert_ids = {str(i) for i in range(start, stop)}
        for key in result:
            layer, marker, parameter = key.partition(".mlp.experts.")
            expert, dot, _ = parameter.partition(".")
            if dot and expert in expert_ids:
                keys_by_layer[layer + marker].append(key)

        limit = self.model_args.num_hidden_layers + (self.model_args.num_nextn_predict_layers if self.include_mtp else 0)
        for layer_id in range(limit):
            if layer_id < self.model_args.first_k_dense_replace and layer_id < self.model_args.num_hidden_layers:
                continue
            prefix = f"model.layers.{layer_id}.mlp.experts."
            if prefix + "up_proj.weight" in raw or prefix + "w13_weight" in raw:
                continue
            gate_up, gate_up_scale, down, down_scale = [], [], [], []
            for expert_id in range(start, stop):
                base = f"{prefix}{expert_id}."
                required = (
                    base + "gate_proj.weight", base + "up_proj.weight",
                    base + "down_proj.weight", base + "down_proj.weight_scale",
                )
                missing = [key for key in required if key not in raw]
                if missing:
                    raise KeyError("missing MoE checkpoint keys: " + ", ".join(missing))
                gate_up.append(torch.cat([raw[required[0]], raw[required[1]]], dim=0))
                gate_scale = raw.get(base + "gate_proj.weight_scale")
                up_scale = raw.get(base + "up_proj.weight_scale")
                if gate_scale is not None and up_scale is not None:
                    gate_up_scale.append(torch.cat([gate_scale, up_scale], dim=0))
                elif up_scale is not None:
                    gate_up_scale.append(up_scale)
                down.append(raw[required[2]])
                down_scale.append(raw[required[3]])

            outputs = {
                prefix + "up_proj.weight": torch.stack(gate_up, dim=0),
                prefix + "down_proj.weight": torch.stack(down, dim=0),
            }
            if gate_up_scale:
                outputs[prefix + "up_proj.weight_scale"] = torch.stack(gate_up_scale, dim=0)
            outputs[prefix + "down_proj.weight_scale"] = torch.stack(down_scale, dim=0)
            for key, value in outputs.items():
                result[key] = self._to_device(value, device)

            for key in keys_by_layer[prefix]:
                del result[key]

            # Shared-expert tensors remain in ``result`` exactly as stored;
            # their operator adapter owns any later layout conversion.


def load_glm5_2_weights(model_dir: str | Path,
                        model_args: Optional[ModelArgsGLM5] = None,
                        *, device: str = "cpu", fuse_moe: bool = True, include_mtp=False,
                        tp_size: int = 1, tp_rank: int = 0,
                        ep_size: int = 1, ep_rank: int = 0) -> dict[str, Any]:
    """Convenience wrapper around :class:`WeightLoader`."""
    return WeightLoader(model_args or ModelArgsGLM5(), model_dir, include_mtp=include_mtp).load(
        device=device, fuse_moe=fuse_moe, tp_size=tp_size, tp_rank=tp_rank,
        ep_size=ep_size, ep_rank=ep_rank)


def normalize_projection_keys(weights, args, *, include_mtp=False):
    """Canonicalize fused FFN, routed expert and Q/KV-A checkpoint names."""
    import torch
    limit = args.num_hidden_layers + (args.num_nextn_predict_layers if include_mtp else 0)
    for layer in range(limit):
        root = f"model.layers.{layer}"
        bias_key = root + ".mlp.e_score_correction_bias"
        if bias_key in weights and root + ".mlp.gate.e_score_correction_bias" not in weights:
            weights[root + ".mlp.gate.e_score_correction_bias"] = weights.pop(bias_key)
        expert = root + ".mlp.experts."
        for old, new in (("w13_weight", "up_proj.weight"), ("w2_weight", "down_proj.weight"),
                         ("w13_weight_scale", "up_proj.weight_scale"), ("w2_weight_scale", "down_proj.weight_scale")):
            if expert + old in weights and expert + new not in weights:
                weights[expert + new] = weights.pop(expert + old)
        moe = layer >= args.first_k_dense_replace or layer >= args.num_hidden_layers
        mlp = root + (".mlp.shared_experts" if moe else ".mlp")
        for suffix in ("weight", "weight_scale", "weight_scale_inv"):
            gate, up, fused = (mlp + f".{part}.{suffix}" for part in ("gate_proj", "up_proj", "gate_up_proj"))
            if fused not in weights and gate in weights and up in weights:
                weights[fused] = torch.cat((weights.pop(gate), weights.pop(up)), dim=0)
        for suffix in ("weight", "weight_scale", "weight_scale_inv"):
            fused = root + ".self_attn.qkv_a_proj_with_mqa." + suffix
            if fused in weights:
                value = weights.pop(fused)
                widths = (args.q_lora_rank, args.kv_lora_rank + args.qk_rope_head_dim)
                if value.shape[0] != sum(widths):
                    raise ValueError(f"fused Q/KV-A checkpoint must be output-major: {fused}")
                qa, kva = value.split(widths, dim=0)
                weights[root + ".self_attn.q_a_proj." + suffix] = qa.contiguous()
                weights[root + ".self_attn.kv_a_proj_with_mqa." + suffix] = kva.contiguous()


def infer_mlp_quantization(weights, args, *, rank_local=False, layer_ids=None):
    """Determine BF16/W8/W4 per module from data dtype and physical byte count."""
    import torch
    plan = {}
    limit = args.num_hidden_layers + args.num_nextn_predict_layers
    selected_layers = range(limit) if layer_ids is None else layer_ids
    for layer in selected_layers:
        moe = layer >= args.first_k_dense_replace or layer >= args.num_hidden_layers
        module = f"model.layers.{layer}.mlp" + (".shared_experts" if moe else "")
        if layer >= args.num_hidden_layers and module + ".gate_up_proj.weight" not in weights:
            continue
        schemes = []
        width = (args.intermediate_size if not moe else
                 args.n_shared_experts * args.moe_intermediate_size)
        for projection in ("gate_up_proj", "down_proj"):
            key = module + f".{projection}.weight"
            if key not in weights:
                raise KeyError(f"missing MLP checkpoint weight: {key}")
            weight = weights[key]
            if weight.dtype in (torch.float16, torch.bfloat16, torch.float32):
                scheme = "bf16"
            elif weight.dtype == torch.float8_e4m3fn:
                scheme = "w8a8_mxfp8"
            elif weight.dtype in (torch.uint8, torch.int8):
                scheme = "w4a8_mxfp"
            else:
                raise ValueError(f"unsupported quantization representation: {key}/{weight.dtype}")
            elements = args.hidden_size * width * (2 if projection == "gate_up_proj" else 1)
            expected = elements // 2 if scheme == "w4a8_mxfp" else elements
            if rank_local and weight.numel() != expected:
                if weight.numel() * args.tp_size != expected:
                    raise ValueError(f"{key}: rank-local representation has {weight.numel()} elements, expected {expected}")
                expected //= args.tp_size
            if weight.numel() != expected:
                raise ValueError(f"{key}: {scheme} representation has {weight.numel()} elements, expected {expected}")
            schemes.append(scheme)
        if schemes[0] != schemes[1]:
            raise ValueError(f"mixed gate/down quantization is unsupported: {module}")
        plan[module] = schemes[0]
    args.mlp_quantization_plan = plan
    return plan


def shard_weights(weights, args):
    """Slice logical column/row parallel weights and corresponding encoded scales."""
    import torch
    if args.tp_size == 1:
        return dict(weights)
    rank, world = args.tp_rank, args.tp_size
    result = {}
    for key, source in weights.items():
        value = source
        axis, gate = None, False
        if key.startswith("lm_head.") or ".shared_head.head." in key:
            axis = 0
        elif ".self_attn.q_b_proj." in key or ".self_attn.kv_b_proj." in key:
            axis = 0
        elif ".self_attn.o_proj." in key:
            axis = 1
        elif ".gate_up_proj." in key or ".experts.up_proj." in key:
            axis, gate = (1 if ".experts." in key else 0), True
        elif ".mlp.gate_proj." in key or ".mlp.up_proj." in key:
            # Checkpoints keep the first dense MLP's gate and up matrices as
            # separate [N, K] projections.  They are fused only after the
            # ordinary TP split in normalize_projection_keys(); slicing the
            # fused result would lose the independent gate/up half mapping.
            axis = 0
        elif ".down_proj." in key:
            axis = 2 if ".experts." in key else 1
        if axis is None:
            result[key] = value
            continue
        scale = ".weight_scale" in key
        expert = ".experts." in key
        if scale and not expert and value.ndim == 4 and value.shape[0] == 1:
            value = value.squeeze(0)
        if scale and value.ndim == (4 if expert else 3):
            # TP slices K/32 scale groups, not the outer K/64 pair axis.
            value = value.flatten(-2)
        packed = ".weight_scale" not in key and value.dtype in (torch.uint8, torch.int8)
        if packed and value.ndim in (4, 5) and tuple(value.shape[-2:]) == (16, 32):
            if value.ndim == 4:
                kb, nb, _, _ = value.shape
                value = value.permute(1, 2, 0, 3).contiguous().reshape(nb * 16, kb * 32)
            else:
                g, kb, nb, _, _ = value.shape
                value = value.permute(0, 2, 3, 1, 4).contiguous().reshape(g, nb * 16, kb * 32)
                if not expert and g == 1:
                    value = value.squeeze(0)
        if value.ndim <= axis or value.shape[axis] % world:
            raise ValueError(f"TP cannot split {key} shape {tuple(value.shape)} on axis {axis}")
        if gate and ".mlp.experts." not in key and ".mlp.shared_experts." not in key:
            if value.shape[axis] % (2 * world):
                raise ValueError(f"fused gate/up halves cannot divide TP size: {key}")
            halves = value.chunk(2, dim=axis)
            value = torch.cat([half.chunk(world, dim=axis)[rank] for half in halves], dim=axis)
        else:
            value = value.chunk(world, dim=axis)[rank]
        # Match the reference loader's square TP Q-B orientation before NZ
        # packing; scales remain in checkpoint output-major order.
        if (key.endswith(".self_attn.q_b_proj.weight")
                and not scale and value.ndim == 2 and value.shape[0] == value.shape[1]):
            value = value.T
        result[key] = value.contiguous()
    return result


__all__ = ["WeightLoader", "load_glm5_2_weights"]
