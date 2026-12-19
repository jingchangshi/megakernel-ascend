# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""On-device verification of GLM 5.2 decentralized Decode session reuse, KV rebind, and isolation."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import os
from pathlib import Path
import tempfile
import weakref

import torch
import torch_npu  # noqa: F401

from triton_dist.mega_kernel_ascend.models_blade.compiler import ensure_mega_backend_registered
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.model_args import ForwardBatchInfo
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import Glm52Runtime, RuntimePlan
from triton_dist.mega_kernel_ascend.test.models import glm5_2_blockrt_runner as bridge
from triton_dist.mega_kernel_ascend.test.models import glm5_2_random_checkpoint as random_ckpt


_FORBIDDEN_LIBS = (
    "libaicpu_manager",
    "libmega",
    "libdefault_callback",
    "libskip_inactive_callback",
    "libprint_callback",
)


def _rope_tables(config: dict, capacity: int) -> dict[str, torch.Tensor]:
    dim = int(config["qk_rope_head_dim"])
    inv = 1.0 / (1000000.0 ** (torch.arange(0, dim, 2).float() / dim))
    angles = torch.arange(capacity).float()[:, None] * inv[None, :]
    return {
        "sin": angles.sin().repeat(1, 2).bfloat16(),
        "cos": angles.cos().repeat(1, 2).bfloat16(),
        "index_rope": torch.cat((angles.cos(), angles.sin()), -1).bfloat16(),
    }


def _step_batch_info(
    base_info: ForwardBatchInfo,
    device_rope: dict[str, torch.Tensor],
    positions: torch.Tensor,
    device: str,
) -> ForwardBatchInfo:
    total_len = int(positions[-1].item()) + 1
    blocks = (total_len + 127) // 128
    return ForwardBatchInfo(
        sin_cos_cache=None,
        k_cache=base_info.k_cache,
        v_cache=base_info.v_cache,
        num_blocks=blocks,
        block_tables=torch.arange(blocks, dtype=torch.int32, device=device).reshape(1, blocks),
        slot_mapping=positions.reshape(-1, 1),
        q_seq_len=torch.tensor([positions.numel()], dtype=torch.int32, device=device),
        kv_seq_len=torch.tensor([total_len], dtype=torch.int32, device=device),
        num_tokens=positions.numel(),
        mask=None,
        mask_type=1,
        mla_sin_cache=device_rope["sin"].index_select(0, positions),
        mla_cos_cache=device_rope["cos"].index_select(0, positions),
        index_rope_positions=positions,
        index_cos_sin_cache=device_rope["index_rope"],
        index_k_buffer=base_info.index_k_buffer,
        index_k_scale_buffer=base_info.index_k_scale_buffer,
    )


def _clone_batch_pool(
    info: ForwardBatchInfo,
    valid_tokens: int,
    positions: torch.Tensor,
    device_rope: dict[str, torch.Tensor],
    device: str,
) -> ForwardBatchInfo:
    """Allocate an isolated KV/index pool and preserve only the valid prefix."""
    kv = []
    for layer_kv in info.k_cache:
        if layer_kv is None:
            kv.append(None)
            continue
        cloned = torch.zeros_like(layer_kv)
        cloned.view(torch.uint8).reshape(-1, layer_kv.shape[-1])[:valid_tokens].copy_(
            layer_kv.view(torch.uint8).reshape(-1, layer_kv.shape[-1])[:valid_tokens]
        )
        kv.append(cloned)
    idx_k = []
    for layer_idx in info.index_k_buffer:
        if layer_idx is None:
            idx_k.append(None)
            continue
        cloned = torch.zeros_like(layer_idx)
        cloned.view(torch.uint8)[:valid_tokens].copy_(layer_idx.view(torch.uint8)[:valid_tokens])
        idx_k.append(cloned)
    idx_s = []
    for layer_s in info.index_k_scale_buffer:
        if layer_s is None:
            idx_s.append(None)
            continue
        cloned = torch.ones_like(layer_s)
        cloned[:valid_tokens].copy_(layer_s[:valid_tokens])
        idx_s.append(cloned)
    total_len = int(positions[-1].item()) + 1
    blocks = (total_len + 127) // 128
    return ForwardBatchInfo(
        sin_cos_cache=None,
        k_cache=kv,
        v_cache=kv,
        num_blocks=blocks,
        block_tables=torch.arange(blocks, dtype=torch.int32, device=device).reshape(1, blocks),
        slot_mapping=positions.reshape(-1, 1),
        q_seq_len=torch.tensor([positions.numel()], dtype=torch.int32, device=device),
        kv_seq_len=torch.tensor([total_len], dtype=torch.int32, device=device),
        num_tokens=positions.numel(),
        mask=None,
        mask_type=1,
        mla_sin_cache=device_rope["sin"].index_select(0, positions),
        mla_cos_cache=device_rope["cos"].index_select(0, positions),
        index_rope_positions=positions,
        index_cos_sin_cache=device_rope["index_rope"],
        index_k_buffer=idx_k,
        index_k_scale_buffer=idx_s,
    )


def _assert_clean_proc_maps() -> None:
    maps_text = Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace")
    matched = sorted({
        line.strip().split()[-1]
        for line in maps_text.splitlines()
        if any(tok in line for tok in _FORBIDDEN_LIBS)
    })
    assert not matched, f"Forbidden AICPU/callback libraries loaded: {matched}"


def test_decode_session_reuse_rebind_and_isolation(device_id: int) -> None:
    """Verify 16-step decode session reuse, external KV pool rebind, weakref cleanup, and multi-session isolation."""
    device = f"npu:{device_id}"
    torch.npu.set_device(device_id)
    ensure_mega_backend_registered()

    capacity = 256
    prefill_tokens = 8
    decode_steps = 16

    with tempfile.TemporaryDirectory(prefix="glm52_decode_lifecycle_") as tmpdir:
        tmp = Path(tmpdir)
        cfg = random_ckpt.configuration(None, 1, False)
        cfg["vocab_size"] = 4096
        cfg["num_nextn_predict_layers"] = 0
        ckpt_dir = random_ckpt.generate(tmp / "ckpt", cfg, seed=17)
        rope_cpu = _rope_tables(cfg, capacity)
        device_rope = {k: v.to(device) for k, v in rope_cpu.items()}

        prefill_ids_cpu = torch.full((prefill_tokens,), 19, dtype=torch.int32)
        prefill_pos_cpu = torch.arange(prefill_tokens, dtype=torch.int64)
        batch_req = {
            "input_ids": prefill_ids_cpu,
            "positions": prefill_pos_cpu,
            **rope_cpu,
        }
        model_cfg = {**cfg}
        decode_token_ids = [23 + ((i * 7) % 100) for i in range(decode_steps)]

        # 1) Primary 1L Dense 8-tok Prefill + 16-step Decode session reuse check.
        rt1 = Glm52Runtime.from_checkpoint(
            str(ckpt_dir),
            layers=1,
            tp_size=1,
            tp_rank=0,
            device=device,
            capacity=capacity,
            rope_tables=rope_cpu,
            runtime_plan=RuntimePlan(execution_backend="decentralized"),
        )
        baseline_logits: list[torch.Tensor] = []
        try:
            info1, ids1, pos1 = bridge._batch(model_cfg, batch_req, ForwardBatchInfo, device)
            with torch.no_grad():
                prefill_logits = rt1.forward(ids1, pos1, info=info1)
            torch.npu.synchronize()
            prefill_rep = rt1.last_builder.runtime_report()
            assert prefill_rep["execution_backend"] == "decentralized"
            assert prefill_rep["context_uploads"] == 1
            assert prefill_rep["callback_uploads"] == 0
            assert prefill_rep["launch_count"] == 1
            assert prefill_rep["expected_gen"] == 1
            baseline_logits.append(prefill_logits.detach().cpu().clone())

            decode_graph_id = None
            decode_aic_ctx = None
            cur_info = info1
            for step in range(decode_steps):
                tok = torch.tensor([decode_token_ids[step]], dtype=torch.int32, device=device)
                pos = torch.tensor([prefill_tokens + step], dtype=torch.int64, device=device)
                cur_info = _step_batch_info(cur_info, device_rope, pos, device)
                with torch.no_grad():
                    logits = rt1.forward(tok, pos, info=cur_info)
                torch.npu.synchronize()
                rep = rt1.last_builder.runtime_report()
                assert rep["execution_backend"] == "decentralized"
                assert rep["context_uploads"] == 1
                assert rep["callback_uploads"] == 0
                assert rep["launch_count"] == step + 1, rep
                assert rep["expected_gen"] == step + 1, rep
                if decode_graph_id is None:
                    decode_graph_id = rep["graph_id"]
                    decode_aic_ctx = rep["aic_context"]
                    assert decode_graph_id != prefill_rep["graph_id"], "Decode should use separate 1-token session"
                else:
                    assert rep["graph_id"] == decode_graph_id, f"Step {step} recaptured Decode session!"
                    assert rep["aic_context"] == decode_aic_ctx
                baseline_logits.append(logits.detach().cpu().clone())

            # 2) External KV pool rebind + poison old pool + 20-cycle weakref/HBM retention check.
            rt_rebind = Glm52Runtime.from_checkpoint(
                str(ckpt_dir),
                layers=1,
                tp_size=1,
                tp_rank=0,
                device=device,
                capacity=capacity,
                rope_tables=rope_cpu,
                runtime_plan=RuntimePlan(execution_backend="decentralized"),
            )
            try:
                info_a, ids_a, pos_a = bridge._batch(model_cfg, batch_req, ForwardBatchInfo, device)
                with torch.no_grad():
                    _ = rt_rebind.forward(ids_a, pos_a, info=info_a)
                    pos_s0 = torch.tensor([prefill_tokens], dtype=torch.int64, device=device)
                    tok_s0 = torch.tensor([decode_token_ids[0]], dtype=torch.int32, device=device)
                    step0_logits = rt_rebind.forward(
                        tok_s0, pos_s0, info=_step_batch_info(info_a, device_rope, pos_s0, device)
                    )
                torch.npu.synchronize()
                torch.testing.assert_close(step0_logits.cpu(), baseline_logits[1], atol=0, rtol=0)
                decode_builder = rt_rebind.last_builder
                rebind_graph_id = decode_builder.runtime_report()["graph_id"]

                # Allocate fresh external KV/index pool B copying the valid prefix of length prefill+1, then poison pool A.
                pos_step1 = torch.tensor([prefill_tokens + 1], dtype=torch.int64, device=device)
                tok_step1 = torch.tensor([decode_token_ids[1]], dtype=torch.int32, device=device)
                info_b = _clone_batch_pool(info_a, prefill_tokens + 1, pos_step1, device_rope, device)
                info_a.k_cache[0].view(torch.uint8).fill_(0xA5)
                info_a.index_k_buffer[0].view(torch.uint8).fill_(0xA5)
                info_a.index_k_scale_buffer[0].fill_(float("nan"))

                with torch.no_grad():
                    step1_logits = rt_rebind.forward(tok_step1, pos_step1, info=info_b)
                torch.npu.synchronize()
                assert rt_rebind.last_builder.runtime_report()["graph_id"] == rebind_graph_id
                torch.testing.assert_close(step1_logits.cpu(), baseline_logits[2], atol=0, rtol=0)
                # Poisoned pool A must remain bit-exact untouched after rebind + Decode run.
                assert bool((info_a.k_cache[0].view(torch.uint8) == 0xA5).all())
                assert bool((info_a.index_k_buffer[0].view(torch.uint8) == 0xA5).all())
                assert bool(torch.isnan(info_a.index_k_scale_buffer[0]).all())

                # 20 rapid external KV pool rebinds -> confirm replaced tensors are GC-collected and HBM stays flat.
                orig_kv_a = info_a.k_cache[0]
                del info_b
                replaced_refs: list[weakref.ref[torch.Tensor]] = []
                gc.collect()
                torch.npu.synchronize()
                alloc_baseline = None
                prev_kv = None
                for cyc in range(20):
                    new_kv = torch.zeros_like(orig_kv_a)
                    if prev_kv is not None:
                        replaced_refs.append(weakref.ref(prev_kv))
                        del prev_kv
                    decode_builder.update_external_addrs([(orig_kv_a, new_kv)])
                    prev_kv = new_kv
                    del new_kv
                    gc.collect()
                    torch.npu.synchronize()
                    if cyc == 0:
                        alloc_baseline = torch.npu.memory_allocated(device_id)
                del prev_kv
                gc.collect()
                alive = [i for i, r in enumerate(replaced_refs) if r() is not None]
                assert not alive, f"Replaced external tensor refs stayed alive after GC: {alive}"
                alloc_after = torch.npu.memory_allocated(device_id)
                assert alloc_after <= alloc_baseline, (
                    f"Device memory grew across 20 rebinds: baseline={alloc_baseline}, after={alloc_after}"
                )
            finally:
                rt_rebind.close()
        finally:
            rt1.close()

        # 3) Sequential second isolated runtime in same process reproduces exact baseline logits.
        rt2 = Glm52Runtime.from_checkpoint(
            str(ckpt_dir),
            layers=1,
            tp_size=1,
            tp_rank=0,
            device=device,
            capacity=capacity,
            rope_tables=rope_cpu,
            runtime_plan=RuntimePlan(execution_backend="decentralized"),
        )
        try:
            info2, ids2, pos2 = bridge._batch(model_cfg, batch_req, ForwardBatchInfo, device)
            with torch.no_grad():
                p_logits2 = rt2.forward(ids2, pos2, info=info2)
            torch.npu.synchronize()
            torch.testing.assert_close(p_logits2.cpu(), baseline_logits[0], atol=0, rtol=0)
            cur_info2 = info2
            for step in range(4):
                tok = torch.tensor([decode_token_ids[step]], dtype=torch.int32, device=device)
                pos = torch.tensor([prefill_tokens + step], dtype=torch.int64, device=device)
                cur_info2 = _step_batch_info(cur_info2, device_rope, pos, device)
                with torch.no_grad():
                    d_logits2 = rt2.forward(tok, pos, info=cur_info2)
                torch.npu.synchronize()
                torch.testing.assert_close(d_logits2.cpu(), baseline_logits[step + 1], atol=0, rtol=0)
        finally:
            rt2.close()

    _assert_clean_proc_maps()
    print(
        f"[PASS] GLM5.2 decentralized decode session lifecycle: 16-step single-session reuse, "
        f"poisoned KV pool rebind isolation, 20-cycle weakref GC/HBM flat check, and multi-session isolation",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=int(os.environ.get("DEVICE_ID", "0")))
    args = parser.parse_args()
    test_decode_session_reuse_rebind_and_isolation(args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
