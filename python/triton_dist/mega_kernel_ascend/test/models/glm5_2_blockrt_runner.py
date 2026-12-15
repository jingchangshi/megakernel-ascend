r"""Generate and compare GLM5.2 BlockRT Golden outputs.

From the Triton checkout on the NPU host (use its existing CANN env)::

    MEGA_RUNTIME_HOME=/path/to/megakernel \
    python python/triton_dist/mega_kernel_ascend/test/models/glm5_2_blockrt_runner.py \
        --model-path /path/to/checkpoint \
        --actual-dir /path/to/actual/rank_0/prefill \
        --out-dir /path/to/new_blockrt_golden

The bridge reads a saved fresh-prefill request and checkpoint, invokes the
public BlockRT GLM5.2 facade, and writes final or named boundary tensors.
Boundary output uses a BlockRT Dump build; final output contains
``final_hidden`` and ``logits``. Cache capacity follows the saved full
``index_rope`` table, and the reference device package is selected from the
BlockRT installation under ``MEGA_RUNTIME_HOME``.  The environment variable is
the default reference runtime.  An explicitly supplied ``--runtime-home``
overrides it.
Use ``--generate-only`` to write Golden tensors or ``--compare-only`` to
compare an existing Golden directory on the host.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


PYTHON_ROOT = Path(__file__).resolve().parents[4]
TRITON_ROOT = PYTHON_ROOT.parent
LAYER_BOUNDARIES = {
    "input_norm": "output_inputLayernormOp",
    "attention": "output_selfAttnOp",
    "post_attention_norm": "output_postAttnLayernormOp",
    "residual": "residual_after_postAttnLayernormOp",
    "hidden": "output_postprocessLayerOp",
    "mlp.output": "output_mlpOp",
    "self_attn.q_a": "attention_q_a_projection",
    "self_attn.q_a_quantized": "attention_q_a_norm_quantized",
    "self_attn.q_a_scale": "attention_q_a_norm_scale",
    "self_attn.kv_a": "attention_kv_a_projection",
    "self_attn.q": "attention_q_absorbed",
    "self_attn.topk": "attention_topk_indices",
    "self_attn.latent": "attention_latent_output",
    "self_attn.value_projection": "attention_value_output",
}
DENSE_BOUNDARIES = {
    "mlp.gate_up": "dense_gate_up_output",
    "mlp.swiglu": "dense_swiglu_output",
}
MOE_BOUNDARIES = {
    "mlp.gate.logits": "moe_router_logits",
    "mlp.gate.expert_ids": "moe_topk_ids",
    "mlp.gate.topk_weights": "moe_topk_weights",
    "mlp.experts.counts": "routed_expert_cumsum",
    "mlp.experts.row_indices": "routed_expanded_row_idx",
    "mlp.experts.gate_up": "routed_gate_up_output",
    "mlp.experts.swiglu": "routed_swiglu_output",
    "mlp.experts.down": "routed_down_output",
    "mlp.experts.output": "routed_finalize_output",
    "mlp.shared_experts.gate_up": "output_sharedExpertsGateUpProjOp",
    "mlp.shared_experts.swiglu": "output_sharedExpertsSiluAndMulOp",
    "mlp.shared_experts.output": "output_sharedExpertsOp",
}


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_case(actual, model_path):
    """Read only request/config, never TD intermediate values for reference execution."""
    import torch
    config = json.loads((actual / "config.json").read_text(encoding="utf-8"))
    request = torch.load(actual / "request.pt", map_location="cpu", weights_only=True)
    if config.get("tp_size", 1) != 1 or config.get("tp_rank", 0) != 0:
        raise ValueError("bridge request must use TP1/rank0")
    if request.get("kind") != "fresh_prefill":
        raise ValueError("request kind must be fresh_prefill")
    ids, positions = request["input_ids"], request["positions"]
    count = ids.numel()
    if (count < 1 or ids.ndim != 1 or ids.dtype != torch.int32
            or positions.dtype != torch.int64 or positions.shape != ids.shape
            or not torch.equal(positions, torch.arange(count, dtype=torch.int64))):
        raise ValueError("expected nonempty int32 IDs and contiguous int64 positions starting at zero")
    if not bool(((ids >= 0) & (ids < int(config["vocab_size"]))).all()):
        raise ValueError("input token outside checkpoint vocabulary")
    dim = int(config["qk_rope_head_dim"])
    for key in ("sin", "cos", "index_rope"):
        value = request[key]
        if (value.dtype != torch.bfloat16 or value.ndim != 2 or value.shape[1] != dim
                or value.shape[0] < count or not bool(torch.isfinite(value.float()).all())):
            raise ValueError(f"invalid BF16 {key} table")
    if int(config["num_hidden_layers"]) < 1:
        raise ValueError("layer count must be positive")
    checkpoint = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    for key, value in checkpoint.items():
        if key in config and key not in {"num_hidden_layers", "quantization_config"} and config[key] != value:
            raise ValueError(f"TD config differs from checkpoint at {key}")
    if int(config["num_hidden_layers"]) > int(checkpoint["num_hidden_layers"]):
        raise ValueError("requested layer count exceeds checkpoint")
    return config, request


def _identity(actual, model_path, scope):
    return {"request_sha256": _sha256(actual / "request.pt"),
            "config_sha256": _sha256(actual / "config.json"),
            "checkpoint_config_sha256": _sha256(model_path / "config.json"),
            "model_path": str(model_path), "scope": scope}


def _check_output_location(out, *protected):
    for root in protected:
        if out == root or out.is_relative_to(root) or root.is_relative_to(out):
            raise ValueError(f"Golden output must be separate from protected directory {root}")


def _runtime_home(explicit=None):
    """Resolve the one runtime tree used by the Golden worker.

    The parent pipeline exports ``MEGA_RUNTIME_HOME`` so the reference and TD
    workers use the same megakernel checkout.  An explicit ``--runtime-home``
    takes precedence over an inherited environment variable.
    """
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    value = os.environ.get("MEGA_RUNTIME_HOME")
    if value:
        return Path(value).expanduser().resolve()
    return (TRITON_ROOT.parent / "megakernel").resolve()


def _worker_env(runtime_home, out):
    """Use the prepared environment and explicitly selected runtime directory."""
    env = os.environ.copy()
    env.update(MEGA_RUNTIME_HOME=str(runtime_home),
               MEGA_KERNEL_HOME=str(runtime_home / "output"),
               MEGA_KERNEL_DIR=str(runtime_home))
    return env


def _batch(config, request, batch_type, device, *, min_cache_blocks=0):
    """Preserve fresh-prefill cache bytes using BlockRT's input shape contract."""
    import torch
    count = request["input_ids"].numel()
    blocks = (count + 127) // 128
    cache_blocks = max(min_cache_blocks, (request["index_rope"].shape[0] + 127) // 128)
    layers = int(config["num_hidden_layers"])
    latent, rope = int(config["kv_lora_rank"]), int(config["qk_rope_head_dim"])
    if latent % 128:
        raise ValueError("packed KV cache requires latent width divisible by 128")
    record_bytes = latent + 2 * rope + 4 * (latent // 128)
    def tensor(value):
        return value.to(device).contiguous()
    kv = [torch.zeros((cache_blocks, 128, 1, record_bytes), dtype=torch.uint8, device=device)
          .view(torch.float8_e4m3fn) for _ in range(layers)]
    # ScatterUpdate's schema reads two axes for data, indices and updates.
    # DSAIndexer reshapes these flat caches to PA_BSND for the attention op.
    keys = [torch.zeros((cache_blocks * 128, int(config["index_head_dim"])),
                        dtype=torch.uint8, device=device).view(torch.float8_e4m3fn) for _ in range(layers)]
    scales = [torch.ones((cache_blocks * 128, 1), dtype=torch.float32, device=device) for _ in range(layers)]
    info = batch_type(sin_cos_cache=None, k_cache=kv, v_cache=kv, num_blocks=blocks,
                      block_tables=torch.arange(blocks, dtype=torch.int32, device=device).reshape(1, blocks),
                      slot_mapping=tensor(request["positions"]).reshape(-1, 1),
                      q_seq_len=torch.tensor([count], dtype=torch.int32, device=device),
                      kv_seq_len=torch.tensor([count], dtype=torch.int32, device=device),
                      num_tokens=count, mask=None, mask_type=1,
                      mla_sin_cache=tensor(request["sin"][:count]),
                      mla_cos_cache=tensor(request["cos"][:count]),
                      index_rope_positions=tensor(request["positions"]),
                      index_cos_sin_cache=tensor(request["index_rope"]),
                      index_k_buffer=keys, index_k_scale_buffer=scales)
    return info, tensor(request["input_ids"]), tensor(request["positions"])


def _semantic_tensors(model, config):
    """Map reference names without reshaping according to TD output values."""
    layers = model.model.model.layers
    values = {"embedding": layers[0]._semantic_dump_tensors["input_decoderLayerOp"]}
    for index, layer in enumerate(layers):
        mapping = dict(LAYER_BOUNDARIES)
        mapping.update(DENSE_BOUNDARIES if index < int(config["first_k_dense_replace"]) else MOE_BOUNDARIES)
        if layer.self_attn.indexer is not None:
            mapping.update({"self_attn.indexer.rope_q": "attention_indexer_query",
                            "self_attn.indexer.rope_k": "attention_indexer_key"})
        source = layer._semantic_dump_tensors
        if layer.self_attn.indexer is not None and any(
                source.get(name) is None for name in
                ("attention_indexer_query", "attention_indexer_key")):
            # Older BlockRT models omit these semantic aliases. Read the live
            # outputs of this graph's captured node. Dump mode preserves them.
            nodes = [node for node in model._last_graph._nodes
                     if node.op_name.endswith("indexer_rope")
                     and node.layer_id == f"layer{index}"]
            if len(nodes) != 1 or len(nodes[0].outputs) != 2:
                raise RuntimeError(f"BlockRT has no unique Indexer RoPE boundary for layer{index}")
            source = dict(source)
            for name, value in zip(("attention_indexer_query", "attention_indexer_key"), nodes[0].outputs):
                if source.get(name) is None:
                    source[name] = value
        for suffix, name in mapping.items():
            if name not in source or source[name] is None:
                raise RuntimeError(f"BlockRT is missing required boundary layer{index}:{name}")
            value = source[name]
            if suffix == "self_attn.value_projection":
                value = value.reshape(value.shape[0], -1)
            if suffix == "self_attn.topk":
                value = value.reshape(config["_tokens"], -1)
            if suffix == "self_attn.indexer.rope_k":
                value = value.reshape(config["_tokens"], 1, config["index_head_dim"])
            if suffix == "self_attn.indexer.rope_q":
                value = value.reshape(config["_tokens"], config["index_n_heads"], config["index_head_dim"])
            values[f"model.layers.{index}.{suffix}"] = value
    return values


def _run_blockrt(args, actual, runtime_home, model_path, out):
    import torch
    config, request = _load_case(actual, model_path)
    sys.path.insert(0, str(runtime_home / "python"))
    import torch_npu
    import blockrt
    import ascendmk_dp
    import ascendmk_rt
    from blockrt.models.glm_5_2.glm5_2 import Glm52MegaKernel
    from blockrt.models.glm_5_2.model_args import ModelArgsGLM5, ForwardBatchInfo
    from blockrt.models.glm_5_2.weight_loader import load_glm5_2_weights
    from blockrt.ops.ascendc import blockrt_ops
    import torch.distributed as dist
    sources = {module.__name__: str(Path(module.__file__).resolve())
               for module in (blockrt, ascendmk_dp, ascendmk_rt, blockrt_ops)}
    if not Path(blockrt.__file__).resolve().is_relative_to(runtime_home / "python"):
        raise RuntimeError("loaded BlockRT source is not from MEGA_RUNTIME_HOME/python")
    for module in (ascendmk_dp, ascendmk_rt, blockrt_ops):
        if not Path(module.__file__).resolve().is_relative_to(runtime_home / "output" / "lib"):
            raise RuntimeError(f"{module.__name__} must load from MEGA_RUNTIME_HOME/output/lib: {module.__file__}")
    if args.scope == "boundaries" and not getattr(ascendmk_rt, "TENSOR_DUMP_ENABLED", False):
        raise RuntimeError("boundary Golden requires BlockRT built with -p A5 -t Dump; use --scope final for Release")
    print("[BLOCKRT_SOURCE] " + json.dumps(sources), flush=True)
    torch.npu.set_device(args.device_id)
    model_args = ModelArgsGLM5()
    for key, value in config.items():
        if hasattr(model_args, key) and key != "mlp_quantization_plan":
            setattr(model_args, key, value)
    # Keep the reference loader's dense loops within this requested prefix.
    model_args.first_k_dense_replace = min(
        model_args.first_k_dense_replace, model_args.num_hidden_layers)
    dist.init_process_group("hccl", init_method=args.init_method, rank=0, world_size=1)
    try:
        # TP1 AllReduce/AllGather are identities in the unmodified BlockRT
        # model. Initializing shmem here would add an unnecessary failure
        # point before any model operator runs.
        device = f"npu:{args.device_id}"
        weights = load_glm5_2_weights(str(model_path), model_args=model_args,
                                     device=device, tp_size=1, tp_rank=0)
        model = Glm52MegaKernel(model_args, weights, tp_size=1, tp_rank=0)
        info, ids, positions = _batch(config, request, ForwardBatchInfo, device)
        torch.npu.synchronize()
        with torch.no_grad():
            logits = model.forward(info, ids, positions, None, None)
        torch.npu.synchronize()
        values = {"final_hidden": model.last_hidden_states, "logits": logits}
        config["_tokens"] = ids.numel()
        if args.scope == "boundaries":
            values.update(_semantic_tensors(model, config))
        semantic = out / "semantic"
        semantic.mkdir()
        metadata = {}
        for name, value in values.items():
            observed = value.detach().cpu()
            if not bool(torch.isfinite(observed.float()).all()):
                raise AssertionError(f"BlockRT produced nonfinite {name}")
            torch.save(observed, semantic / f"{name}.pt")
            metadata[name] = {"shape": list(observed.shape), "dtype": str(observed.dtype),
                              "sha256": _sha256(semantic / f"{name}.pt")}
        revision = subprocess.run(["git", "-C", str(runtime_home), "rev-parse", "HEAD"],
                                  capture_output=True, text=True, check=False)
        manifest = {"kind": "blockrt_ascendc_golden", "status": "generated",
                    **_identity(actual, model_path, args.scope), "runtime_home": str(runtime_home),
                    "blockrt_commit": revision.stdout.strip() if revision.returncode == 0 else None,
                    "sources": sources, "boundaries": metadata,
                    "layer_count": config["num_hidden_layers"], "tokens": ids.numel(),
                    "cache_capacity": request["index_rope"].shape[0],
                    "initial_cache": "zero_kv_zero_index_keys_unit_index_scales",
                    "op_names": [node.op_name for node in model._last_graph.nodes]}
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[GOLDEN_GENERATED] boundaries={len(values)} output={out}", flush=True)
    finally:
        dist.destroy_process_group()


def _compare(actual, model_path, out, scope, atol, rtol):
    import torch
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("kind") != "blockrt_ascendc_golden" or manifest.get("status") != "generated":
        raise ValueError("Golden generation did not complete")
    for key, value in _identity(actual, model_path, scope).items():
        if manifest.get(key) != value:
            raise ValueError(f"Golden does not match this request/config/checkpoint/scope: {key}")
    semantic = out / "semantic"
    expected_names = set(manifest["boundaries"])
    if set(p.stem for p in semantic.glob("*.pt")) != expected_names or not {"logits", "final_hidden"} <= expected_names:
        raise ValueError("Golden boundary file set is incomplete or has extra tensors")
    # Compare in a separate directory; preserve the original CPU Golden report.
    stage = Path(tempfile.mkdtemp(prefix="comparison_", dir=out))
    dtype_failures = []
    for name, metadata in manifest["boundaries"].items():
        path = semantic / f"{name}.pt"
        if metadata["sha256"] != _sha256(path):
            raise ValueError(f"Golden boundary changed: {name}")
        source = actual / path.name
        if source.is_file():
            shutil.copyfile(source, stage / path.name)
            a = torch.load(source, map_location="cpu", weights_only=True)
            b = torch.load(path, map_location="cpu", weights_only=True)
            if a.dtype != b.dtype:
                dtype_failures.append(name)
    sys.path.insert(0, str(PYTHON_ROOT))
    from triton_dist.mega_kernel_ascend.test.models.compare_glm5_2_outputs import compare_directories
    failure = None
    try:
        compare_directories(stage, semantic, atol=atol, rtol=rtol)
    except AssertionError as error:
        failure = error
    report_path = stage / "comparison.json"
    if dtype_failures:
        reports = json.loads(report_path.read_text(encoding="utf-8"))
        for row in reports:
            if row["name"] in dtype_failures:
                row.update(passed=False, dtype_error="BlockRT and TD boundary dtypes differ")
        report_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    shutil.copyfile(report_path, out / "comparison.json")
    print(f"[BLOCKRT_COMPARISON] report={out / 'comparison.json'}", flush=True)
    if failure is not None or dtype_failures:
        raise AssertionError(f"BlockRT comparison failed; dtype_failures={dtype_failures}; {failure or ''}")
    print(f"[PASS] BlockRT {scope} reference; checked={len(expected_names)}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runtime-home", type=Path, default=None,
                        help="megakernel runtime; defaults to MEGA_RUNTIME_HOME")
    parser.add_argument(
        "--model-path", type=Path,
        default=Path(os.environ["GLM52_MODEL_PATH"])
        if os.environ.get("GLM52_MODEL_PATH") else None,
        required=not bool(os.environ.get("GLM52_MODEL_PATH")),
        help="checkpoint directory; can also be provided through GLM52_MODEL_PATH",
    )
    parser.add_argument("--actual-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--scope", choices=("boundaries", "final"), default="boundaries")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument(
        "--init-method", default=os.environ.get("GLM52_INIT_METHOD"),
        help="distributed init URL; can also be provided through GLM52_INIT_METHOD",
    )
    parser.add_argument("--timeout", type=float, default=1800, help="BlockRT child deadline in seconds")
    parser.add_argument("--atol", type=float, default=0.1)
    parser.add_argument("--rtol", type=float, default=0.02)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--generate-only", action="store_true")
    mode.add_argument("--compare-only", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.init_method is None:
        raise ValueError("provide --init-method or set GLM52_INIT_METHOD")
    actual, model_path, out = (p.resolve() for p in (args.actual_dir, args.model_path, args.out_dir))
    runtime_home = _runtime_home(args.runtime_home)
    _check_output_location(out, actual, runtime_home, model_path, TRITON_ROOT)
    if args.device_id < 0 or args.timeout <= 0 or args.atol < 0 or args.rtol < 0:
        raise ValueError("device, timeout and tolerances must be valid nonnegative values")
    _load_case(actual, model_path)
    if args.worker:
        _run_blockrt(args, actual, runtime_home, model_path, out)
        return 0
    if not args.compare_only:
        if not (runtime_home / "python" / "blockrt").is_dir() or not (runtime_home / "output" / "lib").is_dir():
            raise FileNotFoundError("MEGA_RUNTIME_HOME requires python/blockrt and built output/lib")
        out.mkdir(parents=True, exist_ok=False)
        (out / "tmp").mkdir()
        command = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker",
                   "--runtime-home", str(runtime_home), "--model-path", str(model_path),
                   "--actual-dir", str(actual), "--out-dir", str(out), "--scope", args.scope,
                   "--device-id", str(args.device_id), "--init-method", args.init_method]
        print("[BLOCKRT_CHILD] " + json.dumps(command), flush=True)
        subprocess.run(command, cwd=out, env=_worker_env(runtime_home, out), check=True, timeout=args.timeout)
    if not args.generate_only:
        _compare(actual, model_path, out, args.scope, args.atol, args.rtol)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
