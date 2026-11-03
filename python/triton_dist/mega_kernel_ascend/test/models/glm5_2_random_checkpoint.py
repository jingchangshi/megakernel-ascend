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


FORMAT = "glm52-random-checkpoint-v1"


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


def generate(root, config, seed):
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
    identity = {"format": FORMAT, "seed": seed, "config": config,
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
        return destination
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".pending_", dir=root) as temporary:
        stage = Path(temporary) / "checkpoint"
        stage.mkdir()
        (stage / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        tensors, mapping, nbytes, shard_id = {}, {}, 0, 0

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
            if nbytes + size > 128 * 1024 * 1024:
                flush()
            value = _tensor(name, shape, kind, config, seed)
            tensors[name] = value
            nbytes += size
            del value
        flush()
        (stage / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}), encoding="utf-8")
        manifest = {"identity": identity, "files": {p.name: _hash(p) for p in stage.iterdir()}}
        (stage / "random.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        stage.rename(destination)
    return destination
