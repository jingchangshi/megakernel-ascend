"""SGLang NextN names -> TD absolute-layer checkpoint names.

Input tensors are rank-local, as in BlockRT's weight_dict API.  Operator
tiling and encoded quantization payloads are not changed by this adapter.
"""
from .weight_loader import normalize_projection_keys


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
    normalize_projection_keys(result, args, include_mtp=True)
    return result
