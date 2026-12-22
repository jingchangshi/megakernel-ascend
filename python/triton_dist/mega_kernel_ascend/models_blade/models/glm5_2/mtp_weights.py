"""SGLang NextN names -> TD absolute-layer checkpoint names.

Input tensors are rank-local, as in BlockRT's weight_dict API.  Operator
tiling and encoded quantization payloads are not changed by this adapter.
"""
from .weight_loader import normalize_projection_keys

_STACKED_EXPERT_SUFFIXES = frozenset({
    "up_proj.weight", "up_proj.weight_scale",
    "down_proj.weight", "down_proj.weight_scale",
    "w13_weight", "w13_weight_scale",
    "w2_weight", "w2_weight_scale",
})


def _expert_partition(args):
    num_experts = int(getattr(args, "n_routed_experts", 0))
    ep_size = int(getattr(args, "ep_size", 1))
    ep_rank = int(getattr(args, "ep_rank", 0))
    if ep_size < 1 or not 0 <= ep_rank < ep_size:
        raise ValueError("invalid EP size/rank")
    if num_experts <= 0 or num_experts % ep_size:
        raise ValueError("routed experts must divide EP size")
    local = num_experts // ep_size
    start = ep_rank * local
    return num_experts, ep_size, start, start + local


def _split_expert_key(name):
    marker = ".mlp.experts."
    if marker not in name:
        return None
    prefix, rest = name.split(marker, 1)
    expert, dot, suffix = rest.partition(".")
    if dot and expert.isdigit():
        return prefix + marker, int(expert), suffix
    return prefix + marker, None, rest


def _slice_or_filter_mtp_experts(weights, args):
    """Shard full MTP weights or assemble an existing rank-local shard.

    Per-expert keys use global IDs unless a layer has exactly the complete
    zero-based set of local IDs.
    """
    num_experts, ep_size, start, stop = _expert_partition(args)
    if ep_size == 1:
        return dict(weights)
    local_experts = stop - start
    result = {}
    per_expert = {}
    for name, value in weights.items():
        parts = _split_expert_key(name)
        if parts is None:
            result[name] = value
            continue
        prefix, expert_id, suffix = parts
        if expert_id is not None:
            per_expert.setdefault(prefix, {}).setdefault(expert_id, {})[suffix] = value
            continue
        if (suffix in _STACKED_EXPERT_SUFFIXES and hasattr(value, "shape")
                and int(getattr(value, "ndim", 0)) > 0):
            if int(value.shape[0]) == num_experts:
                value = value[start:stop].contiguous()
            elif int(value.shape[0]) != local_experts:
                raise ValueError(
                    f"{name}: expert shard has {int(value.shape[0])} entries, "
                    f"expected {num_experts} or {local_experts}")
        result[name] = value
    local_ids = range(local_experts)
    local_id_set = set(local_ids)
    global_ids = range(start, stop)
    for prefix, by_expert in per_expert.items():
        has_up = any(key in result for key in (
            prefix + "up_proj.weight", prefix + "w13_weight"))
        has_down = any(key in result for key in (
            prefix + "down_proj.weight", prefix + "w2_weight"))
        if has_up and has_down:
            continue
        import torch
        gate_up, gate_up_scale, down, down_scale = [], [], [], []
        expert_ids = local_ids if by_expert.keys() == local_id_set else global_ids
        for expert_id in expert_ids:
            entry = by_expert.get(expert_id)
            if entry is None:
                raise KeyError(f"missing MTP MoE expert {expert_id} under {prefix}")
            required = []
            if not has_up:
                required.extend(("gate_proj.weight", "up_proj.weight"))
            if not has_down:
                required.extend(("down_proj.weight", "down_proj.weight_scale"))
            missing = [key for key in required if key not in entry]
            if missing:
                raise KeyError(
                    f"missing MTP MoE checkpoint keys under {prefix}{expert_id}: "
                    + ", ".join(missing))
            if not has_up:
                gate_up.append(torch.cat([
                    entry["gate_proj.weight"], entry["up_proj.weight"]], dim=0))
                gate_scale = entry.get("gate_proj.weight_scale")
                up_scale = entry.get("up_proj.weight_scale")
                if gate_scale is not None and up_scale is not None:
                    gate_up_scale.append(torch.cat([gate_scale, up_scale], dim=0))
                elif up_scale is not None:
                    gate_up_scale.append(up_scale)
                elif gate_scale is not None:
                    gate_up_scale.append(gate_scale)
            if not has_down:
                down.append(entry["down_proj.weight"])
                down_scale.append(entry["down_proj.weight_scale"])
        if not has_up:
            result[prefix + "up_proj.weight"] = torch.stack(gate_up, dim=0)
            if gate_up_scale:
                if len(gate_up_scale) != local_experts:
                    raise ValueError(f"{prefix}gate/up scales must cover every local expert")
                result[prefix + "up_proj.weight_scale"] = torch.stack(
                    gate_up_scale, dim=0)
        if not has_down:
            result[prefix + "down_proj.weight"] = torch.stack(down, dim=0)
            result[prefix + "down_proj.weight_scale"] = torch.stack(
                down_scale, dim=0)
    return result


def map_mtp_weight_name(name, args):
    start, count = args.num_hidden_layers, args.num_nextn_predict_layers
    if name.startswith("mtp_model.layers."):
        _, _, offset, relative = name.split(".", 3)
        offset = int(offset)
        if not 0 <= offset < count:
            return None
        return f"model.layers.{start + offset}.{relative.removeprefix('mtp_block.')}"
    if name.startswith("model.layers."):
        _, _, layer, relative = name.split(".", 3)
        if not start <= int(layer) < start + count or relative.startswith("embed_tokens."):
            return None
        return f"model.layers.{layer}.{relative.removeprefix('mtp_block.')}"
    for source in ("model.embed_tokens.", "embed_tokens."):
        if name.startswith(source):
            return "model.embed_tokens." + name[len(source):]
    for source, target in (
        ("lm_head.", "shared_head.head."),
        ("model.shared_head.", "shared_head."),
        ("model.decoder.", ""),
        ("model.enorm.", "enorm."),
        ("model.hnorm.", "hnorm."),
        ("model.eh_proj.", "eh_proj."),
    ):
        if name.startswith(source):
            return f"model.layers.{start}." + target + name[len(source):].removeprefix("mtp_block.")
    return None


def prepare_mtp_weights(weights, args):
    """Canonicalize names, scale aliases and fused Q/KV-A tensors."""
    result = {}
    for source, value in dict(weights).items():
        name = map_mtp_weight_name(source, args)
        if name is None:
            continue
        if name.endswith("weight_scale_inv"):
            name = name[:-len("_inv")]
        if name in result:
            raise ValueError(f"multiple MTP weights map to {name}")
        result[name] = value
    if not result:
        raise ValueError("MTP weight dictionary contains no recognized tensors")
    if int(getattr(args, "ep_size", 1)) > 1:
        result = _slice_or_filter_mtp_experts(result, args)
    normalize_projection_keys(result, args, include_mtp=True)
    return result
