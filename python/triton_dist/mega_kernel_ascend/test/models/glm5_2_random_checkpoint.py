"""Deterministic HF checkpoint fixtures shared by Golden and TD.

Only input data is generated here. Each model's public checkpoint loader owns
TP sharding, weight fusion and device layout conversion.
"""

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import tempfile


FORMAT = "glm52-random-checkpoint-v2"


def _source_name(name, templates):
    if name.startswith("model.layers."):
        _, _, layer, suffix = name.split(".", 3)
        return f"model.layers.{templates.get(layer, layer)}.{suffix}"
    return name


def load_weights(loader, checkpoint, *args, **kwargs):
    """Adapt Golden's reader before its ordinary TP/layout transformations.

    TD understands the same index metadata directly. The reference adaptation
    is scoped to one load; neither implementation shares layer tensor storage.
    """
    import importlib
    from unittest.mock import patch

    index_path = Path(checkpoint) / "model.safetensors.index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    templates = index.get("metadata", {}).get("random_layer_templates", {})
    if not templates:
        return loader(str(checkpoint), *args, **kwargs)
    # The logical-TP fixture may already wrap the public loader. Patch the
    # underlying reference reader rather than the wrapper's Python module.
    module = importlib.import_module("blockrt.models.glm_5_2.weight_loader")
    original = module.safe_open
    by_shard = {}
    for name, shard in index["weight_map"].items():
        by_shard.setdefault(shard, []).append(name)

    class Slice:
        def __init__(self, view):
            self.view = view

        def get_shape(self):
            return self.view.get_shape()

        def __getitem__(self, item):
            return self.view[item].clone()

    class Reader:
        def __init__(self, filename, *reader_args, **reader_kwargs):
            self.reader = original(filename, *reader_args, **reader_kwargs)
            self.names = by_shard[Path(filename).name]

        def __enter__(self):
            self.reader.__enter__()
            return self

        def __exit__(self, *exc):
            return self.reader.__exit__(*exc)

        def keys(self):
            return self.names

        def get_tensor(self, name):
            source = _source_name(name, templates)
            value = self.reader.get_tensor(source)
            return value.clone() if source != name else value

        def get_slice(self, name):
            source = _source_name(name, templates)
            value = self.reader.get_slice(source)
            return Slice(value) if source != name else value

    with patch.object(module, "safe_open", Reader):
        return loader(str(checkpoint), *args, **kwargs)


def configuration(path, layers, full_model):
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.model_args import ModelArgsGLM5

    config = asdict(ModelArgsGLM5())
    if path is not None:
        config.update(json.loads(Path(path).read_text(encoding="utf-8")))
    if not full_model:
        config["num_hidden_layers"] = layers
    # This describes the generated architecture, identically for both models;
    # it is not a separate configuration passed only to Golden's loader.
    config["first_k_dense_replace"] = min(config["first_k_dense_replace"], config["num_hidden_layers"])
    config["mlp_quantization_plan"] = None
    return config


def _specifications(c):
    """Yield checkpoint ND tensors, before either implementation preprocesses them."""
    h, f, m = c["hidden_size"], c["intermediate_size"], c["moe_intermediate_size"]
    heads, q, kv = c["num_attention_heads"], c["q_lora_rank"], c["kv_lora_rank"]
    rope, nope, value = c["qk_rope_head_dim"], c["qk_nope_head_dim"], c["v_head_dim"]

    def linear(name, n, k, kind="fp8"):
        yield name + ".weight", (n, k // 2 if kind == "fp4" else k), kind
        if kind in ("fp8", "fp4"):
            yield name + ".weight_scale", (n, k // 32), "fp4_scale" if kind == "fp4" else "scale"

    yield "model.embed_tokens.weight", (c["vocab_size"], h), "bf16"
    yield "model.norm.weight", (h,), "norm"
    yield "lm_head.weight", (c["vocab_size"], h), "bf16"
    count = c["num_hidden_layers"]
    for layer in range(count + c["num_nextn_predict_layers"]):
        p = f"model.layers.{layer}"
        yield p + ".input_layernorm.weight", (h,), "norm"
        yield p + ".post_attention_layernorm.weight", (h,), "norm"
        a = p + ".self_attn"
        yield from linear(a + ".q_a_proj", q, h)
        yield from linear(a + ".q_b_proj", heads * (nope + rope), q)
        yield from linear(a + ".kv_a_proj_with_mqa", kv + rope, h)
        yield from linear(a + ".kv_b_proj", heads * (nope + value), kv, "bf16")
        yield from linear(a + ".o_proj", h, heads * value)
        yield a + ".q_a_layernorm.weight", (q,), "norm32"
        yield a + ".kv_a_layernorm.weight", (kv,), "norm32"
        # Indexer modules exist on every layer; shared-topk layers may skip
        # executing them, but their parameters are still part of the model.
        idx = a + ".indexer"
        yield from linear(idx + ".wq_b", c["index_n_heads"] * c["index_head_dim"], q)
        yield from linear(idx + ".wk", c["index_head_dim"], h, "bf16")
        yield from linear(idx + ".weights_proj", c["index_n_heads"], h, "bf16")
        yield idx + ".k_norm.weight", (c["index_head_dim"],), "norm32"
        yield idx + ".k_norm.bias", (c["index_head_dim"],), "zero32"
        if layer < c["first_k_dense_replace"]:
            for name, n, k in (("gate_proj", f, h), ("up_proj", f, h), ("down_proj", h, f)):
                yield from linear(p + ".mlp." + name, n, k)
        else:
            yield from linear(p + ".mlp.gate", c["n_routed_experts"], h, "bf16")
            yield p + ".mlp.gate.e_score_correction_bias", (c["n_routed_experts"],), "zero32"
            for expert in range(c["n_routed_experts"]):
                for name, n, k in (("gate_proj", m, h), ("up_proj", m, h), ("down_proj", h, m)):
                    yield from linear(f"{p}.mlp.experts.{expert}.{name}", n, k, "fp4")
            shared = m * c["n_shared_experts"]
            for name, n, k in (("gate_proj", shared, h), ("up_proj", shared, h), ("down_proj", h, shared)):
                yield from linear(p + ".mlp.shared_experts." + name, n, k)
        if layer >= count:
            yield p + ".enorm.weight", (h,), "norm"
            yield p + ".hnorm.weight", (h,), "norm"
            yield from linear(p + ".eh_proj", h, h * 2, "bf16")
            yield p + ".shared_head.norm.weight", (h,), "norm"
            yield from linear(p + ".shared_head.head", c["vocab_size"], h, "bf16")


def _tensor(name, shape, kind, config, seed):
    import torch

    generator = torch.Generator(device="cpu")
    generator.manual_seed(int.from_bytes(hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8], "little"))
    if kind in ("scale", "fp4_scale"):
        exponent = 127 if kind == "scale" else 127 + round(math.log2(config["initializer_range"]))
        return torch.full(shape, exponent, dtype=torch.uint8)
    if kind == "fp4":
        # All 16 E2M1 nibble encodings are finite; each byte holds two values.
        return torch.randint(0, 256, shape, generator=generator, dtype=torch.uint8)
    if kind in ("norm", "norm32"):
        return torch.ones(shape, dtype=torch.float32 if kind == "norm32" else torch.bfloat16)
    if kind == "zero32":
        return torch.zeros(shape, dtype=torch.float32)
    dtype = torch.float8_e4m3fn if kind == "fp8" else torch.bfloat16
    # Fill in bounded chunks so even a large embedding needs only one output
    # tensor plus a small FP32 temporary, rather than two full copies.
    result = torch.empty(shape, dtype=dtype)
    flat = result.view(-1)
    for offset in range(0, flat.numel(), 1 << 20):
        size = min(1 << 20, flat.numel() - offset)
        flat[offset:offset + size] = (torch.randn(size, generator=generator) * config["initializer_range"]).to(dtype)
    return result


def _hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def generate(root, config, seed, *, share_layers=False):
    """Publish a complete checkpoint atomically; reuse only verified fixtures."""
    import torch
    from safetensors.torch import save_file

    if not 0 <= seed < 2 ** 63:
        raise ValueError("--seed must be in [0, 2**63)")
    if not math.isfinite(config["initializer_range"]) or not 0 < config["initializer_range"] <= 1:
        raise ValueError("random initializer_range must be finite and in (0, 1]")
    if not config["quantized"]:
        raise ValueError("random checkpoint schema uses quantized=True (MXFP8 dense/shared, FP4 routed)")
    for name in ("hidden_size", "intermediate_size", "moe_intermediate_size", "q_lora_rank", "kv_lora_rank"):
        if config[name] <= 0 or config[name] % 64:
            raise ValueError(f"random checkpoint {name} must be a positive multiple of 64")
    identity = {"format": FORMAT, "seed": seed, "config": config, "share_layers": share_layers,
                "torch": torch.__version__, "generator_sha256": _hash(Path(__file__))}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    root = Path(root)
    destination = root / key
    if destination.exists():
        manifest = json.loads((destination / "random.json").read_text(encoding="utf-8"))
        if manifest["identity"] != json.loads(json.dumps(identity)):
            raise ValueError(f"random checkpoint identity mismatch: {destination}")
        for name, digest in manifest["files"].items():
            if _hash(destination / name) != digest:
                raise ValueError(f"random checkpoint changed: {destination / name}")
        print(f"[RANDOM_WEIGHTS] reused=1 share_layers={share_layers} "
              f"logical_bytes={manifest['logical_bytes']} stored_bytes={manifest['stored_bytes']}", flush=True)
        return destination
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pending_", dir=root) as temporary:
        stage = Path(temporary) / "checkpoint"
        stage.mkdir()
        (stage / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        tensors, mapping, nbytes, shard_id = {}, {}, 0, 0
        # Dense and MoE layers have separate representatives. MTP layers and
        # individual experts remain independent. Only checkpoint bytes repeat;
        # each logical layer still owns its ordinary loaded tensor storage.
        templates = {}
        if share_layers:
            dense = config["first_k_dense_replace"]
            for layer in range(config["num_hidden_layers"]):
                source = 0 if layer < dense else dense
                if source != layer:
                    templates[str(layer)] = str(source)
        logical_bytes, stored_bytes = 0, 0

        def flush():
            nonlocal tensors, nbytes, shard_id
            if not tensors:
                return
            filename = f"model-{shard_id:05d}.safetensors"
            save_file(tensors, str(stage / filename))
            mapping.update({name: filename for name in tensors})
            shard_id += 1
            tensors, nbytes = {}, 0

        for name, shape, kind in _specifications(config):
            element_size = 4 if kind in ("norm32", "zero32") else 2 if kind in ("bf16", "norm") else 1
            size = math.prod(shape) * element_size
            logical_bytes += size
            if _source_name(name, templates) != name:
                continue
            if nbytes + size > 128 * 1024 * 1024:
                flush()
            value = _tensor(name, shape, kind, config, seed)
            tensors[name] = value
            nbytes += size
            stored_bytes += size
            del value
        flush()
        weight_map = {name: mapping[_source_name(name, templates)]
                      for name, _, _ in _specifications(config)}
        (stage / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {"random_layer_templates": templates, "total_size": stored_bytes},
            "weight_map": weight_map,
        }), encoding="utf-8")
        manifest = {"identity": identity, "files": {p.name: _hash(p) for p in stage.iterdir()}}
        manifest["logical_bytes"], manifest["stored_bytes"] = logical_bytes, stored_bytes
        (stage / "random.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        stage.rename(destination)
    print(f"[RANDOM_WEIGHTS] reused=0 share_layers={share_layers} "
          f"logical_bytes={logical_bytes} stored_bytes={stored_bytes}", flush=True)
    return destination
