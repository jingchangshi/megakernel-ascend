# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""NPU end-to-end aicpu + decentralized atol=0, rtol=0 parity test for HF FX StageGraphIR."""
from __future__ import annotations

import argparse
import gc
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

# Match the pre-built reference AICPU runtime protocol (ENABLE_PRE_DISPATCH=ON)
# before importing triton_dist/models_blade kernel codegen & driver modules.
os.environ.setdefault("ENABLE_PRE_DISPATCH", "ON")

import safetensors
import torch
import torch_npu  # noqa: F401

from triton_dist.mega_kernel_ascend.models_blade.engine.session import RuntimePlan
from triton_dist.mega_kernel_ascend.models_blade.frontend import CheckpointManifest
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import (
    Glm52HFGraphRuntime,
    Glm52Runtime,
)
from triton_dist.mega_kernel_ascend.models_blade.passes.provider_selection import (
    normalize_op_backends,
)

DEFAULT_REAL_CKPT = "/data/share/GLM-5.2-w4a4c8-mxfp4/layers5-nextn"


def _load_random_checkpoint_module():
    path = Path(__file__).resolve().parent / "glm5_2_random_checkpoint.py"
    spec = importlib.util.spec_from_file_location("glm5_2_random_checkpoint_npu", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["glm5_2_random_checkpoint_npu"] = mod
    spec.loader.exec_module(mod)
    return mod


def _verify_manifest_zero_payload(ckpt_dir: Path, layers: int) -> CheckpointManifest:
    def _forbid_safe_open(*args, **kwargs):
        raise AssertionError("CheckpointManifest.from_dir must not call safetensors.safe_open")

    with patch.object(safetensors, "safe_open", side_effect=_forbid_safe_open):
        manifest = CheckpointManifest.from_dir(ckpt_dir, layers_override=layers)
    assert manifest.has_any_quantized_weights(), f"expected quantized weights in {ckpt_dir}"
    assert manifest.has_tensor("model.embed_tokens.weight")
    assert manifest.has_tensor("lm_head.weight")
    return manifest


def _run_sequence(
    runtime,
    prefill_ids: list[int],
    decode_ids: list[int],
    device: torch.device,
) -> list[tuple[str, torch.Tensor, torch.Tensor]]:
    results: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    # Prefill step
    p_ids = torch.tensor(prefill_ids, dtype=torch.int32, device=device)
    p_pos = torch.arange(0, len(prefill_ids), dtype=torch.int64, device=device)
    logits = runtime.forward(p_ids, p_pos)
    torch.npu.synchronize(device)
    hidden = runtime.last_outputs["final_hidden"]
    results.append(("prefill", logits.detach().cpu().clone(), hidden.detach().cpu().clone()))

    # Autoregressive single-token decode steps
    offset = len(prefill_ids)
    for step_idx, tok in enumerate(decode_ids):
        d_ids = torch.tensor([tok], dtype=torch.int32, device=device)
        d_pos = torch.tensor([offset + step_idx], dtype=torch.int64, device=device)
        logits = runtime.forward(d_ids, d_pos)
        torch.npu.synchronize(device)
        hidden = runtime.last_outputs["final_hidden"]
        results.append(
            (f"decode_{step_idx}", logits.detach().cpu().clone(), hidden.detach().cpu().clone())
        )
    return results


def _compare_sequences(
    label: str,
    ref_steps: list[tuple[str, torch.Tensor, torch.Tensor]],
    hf_steps: list[tuple[str, torch.Tensor, torch.Tensor]],
) -> None:
    assert len(ref_steps) == len(hf_steps), f"{label}: step count mismatch"
    for (ref_name, ref_logits, ref_hidden), (hf_name, hf_logits, hf_hidden) in zip(
        ref_steps, hf_steps, strict=True
    ):
        assert ref_name == hf_name
        assert torch.isfinite(hf_logits).all(), f"{label}/{hf_name}: NaN/Inf in logits"
        assert torch.isfinite(hf_hidden).all(), f"{label}/{hf_name}: NaN/Inf in final_hidden"
        assert hf_logits.shape == ref_logits.shape, (
            f"{label}/{hf_name}: logits shape {hf_logits.shape} != {ref_logits.shape}"
        )
        assert hf_hidden.shape == ref_hidden.shape, (
            f"{label}/{hf_name}: hidden shape {hf_hidden.shape} != {ref_hidden.shape}"
        )
        logits_max_diff = float((hf_logits.float() - ref_logits.float()).abs().max().item())
        hidden_max_diff = float((hf_hidden.float() - ref_hidden.float()).abs().max().item())
        assert torch.equal(hf_logits, ref_logits), (
            f"{label}/{hf_name}: logits mismatch (max_abs_diff={logits_max_diff})"
        )
        assert torch.equal(hf_hidden, ref_hidden), (
            f"{label}/{hf_name}: final_hidden mismatch (max_abs_diff={hidden_max_diff})"
        )
    print(
        f"[PASS] {label}: {len(hf_steps)} step(s) exact torch.equal (atol=0, rtol=0, zero NaN/Inf)",
        flush=True,
    )


def _run_parity_case(
    label: str,
    *,
    ckpt_dir: Path,
    layers: int,
    prefill_ids: list[int],
    decode_ids: list[int],
    device: torch.device,
    execution_backend: str,
    op_backends: dict[str, str],
    tp_size: int = 1,
    tp_rank: int = 0,
    disable_communication: bool = False,
) -> None:
    print(
        f"[RUN] {label}: backend={execution_backend} op_backends={op_backends} "
        f"layers={layers} tp={tp_size} disable_comm={disable_communication}",
        flush=True,
    )
    plan = RuntimePlan(execution_backend=execution_backend)
    expanded_backends = normalize_op_backends(op_backends)

    ref_rt = Glm52Runtime.from_checkpoint(
        ckpt_dir,
        layers=layers,
        tp_size=tp_size,
        tp_rank=tp_rank,
        device=device,
        capacity=4096,
        op_backends=expanded_backends,
        runtime_plan=plan,
        disable_communication=disable_communication,
    )
    try:
        ref_steps = _run_sequence(ref_rt, prefill_ids, decode_ids, device)
    finally:
        ref_rt.close()
        del ref_rt
        gc.collect()
        torch.npu.empty_cache()

    hf_rt = Glm52HFGraphRuntime.from_checkpoint(
        ckpt_dir,
        layers=layers,
        tp_size=tp_size,
        tp_rank=tp_rank,
        device=device,
        capacity=4096,
        op_backends=op_backends,
        runtime_plan=plan,
        disable_communication=disable_communication,
    )
    try:
        hf_steps = _run_sequence(hf_rt, prefill_ids, decode_ids, device)
        assert hf_rt.fx_trace_count == 1, (
            f"{label}: expected single symbolic FX trace across prefill+decode, "
            f"got fx_trace_count={hf_rt.fx_trace_count}"
        )
    finally:
        hf_rt.close()
        del hf_rt
        gc.collect()
        torch.npu.empty_cache()

    _compare_sequences(label, ref_steps, hf_steps)
    print(f"[PASS] {label}: fx_trace_count == 1 verified across prefill(T={len(prefill_ids)}) + {len(decode_ids)} decode steps", flush=True)


def parse_args():
    default_dev = int(os.environ.get("DEVICE_ID", os.environ.get("NPU_ID", "0")))
    parser = argparse.ArgumentParser(
        description="NPU E2E parity test: HF FX StageGraphIR vs Glm52Runtime"
    )
    parser.add_argument("--device-id", type=int, default=default_dev)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--prefill-tokens", type=int, default=8)
    parser.add_argument("--decode-steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--real-checkpoint",
        default=os.environ.get("GLM52_MODEL_PATH") or DEFAULT_REAL_CKPT,
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    torch.npu.set_device(args.device_id)
    device = torch.device(f"npu:{args.device_id}")
    print(f"[INFO] Running HF FX StageGraphIR NPU E2E parity on {device}", flush=True)

    prefill_ids = [101 + i for i in range(args.prefill_tokens)]
    decode_ids = [201 + i for i in range(args.decode_steps)]

    # Test A (mandatory): deterministic 4-layer MXFP8+W4A8 safetensors checkpoint
    rand_mod = _load_random_checkpoint_module()
    cfg = rand_mod.configuration(None, layers=args.layers, full_model=False)
    cfg["num_nextn_predict_layers"] = 0
    with tempfile.TemporaryDirectory(prefix="hf_ir_npu_rand_") as tmpdir:
        ckpt_dir = Path(rand_mod.generate(tmpdir, cfg, seed=args.seed, share_layers=True))
        manifest = _verify_manifest_zero_payload(ckpt_dir, args.layers)
        print(
            f"[INFO] TestA random checkpoint manifest ok: {len(manifest.tensors)} tensors scanned",
            flush=True,
        )
        _run_parity_case(
            "TestA-random-aicpu-td",
            ckpt_dir=ckpt_dir,
            layers=args.layers,
            prefill_ids=prefill_ids,
            decode_ids=decode_ids,
            device=device,
            execution_backend="aicpu",
            op_backends={"*": "td"},
        )
        _run_parity_case(
            "TestA-random-decentralized-td",
            ckpt_dir=ckpt_dir,
            layers=args.layers,
            prefill_ids=prefill_ids,
            decode_ids=decode_ids,
            device=device,
            execution_backend="decentralized",
            op_backends={"*": "td"},
        )
        _run_parity_case(
            "TestA-random-decentralized-auto",
            ckpt_dir=ckpt_dir,
            layers=args.layers,
            prefill_ids=prefill_ids,
            decode_ids=decode_ids,
            device=device,
            execution_backend="decentralized",
            op_backends={"*": "auto"},
        )

    # Test B (automatic when real local quantized checkpoint is present)
    real_path = Path(args.real_checkpoint) if args.real_checkpoint else None
    if real_path is not None and real_path.is_dir():
        real_manifest = _verify_manifest_zero_payload(real_path, args.layers)
        print(
            f"[INFO] TestB real checkpoint manifest ok ({real_path}): "
            f"{len(real_manifest.tensors)} tensors scanned",
            flush=True,
        )
        _run_parity_case(
            "TestB-real-tp1-decentralized-td",
            ckpt_dir=real_path,
            layers=args.layers,
            prefill_ids=prefill_ids,
            decode_ids=decode_ids,
            device=device,
            execution_backend="decentralized",
            op_backends={"*": "td"},
            tp_size=1,
            tp_rank=0,
            disable_communication=False,
        )
        _run_parity_case(
            "TestB-real-logical-tp8-decentralized-td",
            ckpt_dir=real_path,
            layers=args.layers,
            prefill_ids=prefill_ids,
            decode_ids=decode_ids,
            device=device,
            execution_backend="decentralized",
            op_backends={"*": "td"},
            tp_size=8,
            tp_rank=0,
            disable_communication=True,
        )
    else:
        print(f"[SKIP] TestB real checkpoint not found at {real_path}", flush=True)

    print("[ALLPASS] HF FX StageGraphIR NPU E2E parity verified (atol=0, rtol=0)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
