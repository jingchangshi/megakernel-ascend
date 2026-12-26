# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Decentralized GLM5.2 session reuse and KV rebinding on one rank or under TP2 torchrun.

The Golden pipeline owns model accuracy. Here a second session must reproduce
an autoregressive run after switching KV storage while the decode graph is live.
"""

import argparse
import gc
import os
from pathlib import Path
import tempfile
import weakref

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401

from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import Glm52Runtime, RuntimePlan
from triton_dist.mega_kernel_ascend.test.models import glm5_2_random_checkpoint as random_ckpt


def _switch_pool(runtime):
    # One dense layer. Keep the captured objects alive to detect stale writes.
    state = runtime.state
    old = (state.kv[0], state.index_k[0], state.index_scale[0])
    new = tuple(t.clone() for t in old)
    runtime.last_builder.update_external_addrs(zip(old, new))
    for tensor in old:
        tensor.view(torch.uint8).fill_(0xA5)
    return old


def _check_replaced_owners(builder, captured_kv):
    refs = []
    for _ in range(4):
        replacement = torch.zeros_like(captured_kv)
        builder.update_external_addrs([(captured_kv, replacement)])
        refs.append(weakref.ref(replacement))
    del replacement
    torch.npu.synchronize()
    gc.collect()
    assert all(ref() is None for ref in refs[:-1]), "session retained a replaced KV pool"
    assert refs[-1]() is not None, "session released the active KV pool"


@torch.no_grad()
def _decode(checkpoint, device, rank, size, *, rebind):
    runtime = Glm52Runtime.from_checkpoint(
        str(checkpoint), layers=1, tp_size=size, tp_rank=rank, device=device,
        capacity=512 if rebind else 256, runtime_plan=RuntimePlan(execution_backend="decentralized"),
    )
    try:
        # Automatic KV mode updates the captured input and position buffers on replay.
        ids = torch.tensor([11, 23, 37, 41, 53, 61, 73, 89], dtype=torch.int32, device=device)
        logits = runtime.forward(ids, torch.arange(ids.numel(), device=device))
        outputs = [logits.cpu()]
        prefill_id = runtime.last_builder.runtime_report()["graph_id"]
        for step in range(1, 17):
            token = logits[-1:].argmax(dim=-1).int()
            pos = torch.tensor([runtime.state.length], device=device)
            logits = runtime.forward(token, pos)
            outputs.append(logits.cpu())
            builder = runtime.last_builder
            report = builder.runtime_report()
            assert report["execution_backend"] == "decentralized"
            assert report["context_uploads"] == 1 and report["callback_uploads"] == 0
            assert report["launch_count"] == report["expected_gen"] == step
            if step == 1:
                decode_id = report["graph_id"], report["aic_context"]
                assert decode_id[0] != prefill_id
                if rebind:
                    old = _switch_pool(runtime)
            assert (report["graph_id"], report["aic_context"]) == decode_id

        # A rejected append must leave the current session untouched.
        try:
            runtime.forward(token, torch.tensor([runtime.state.capacity], device=device))
        except ValueError as error:
            assert "contiguous appended positions" in str(error)
        else:
            raise AssertionError("out-of-range KV position reached the device")
        assert builder.runtime_report()["launch_count"] == step
        if rebind:
            for tensor in old:
                assert bool((tensor.view(torch.uint8) == 0xA5).all()), "write to replaced KV pool"
            _check_replaced_owners(builder, old[0])
        if size > 1:
            tokens = [int(x[-1].argmax()) for x in outputs]
            ranks = [None] * size
            dist.all_gather_object(ranks, (tokens, report["collective_order"]))
            assert report["collective_order"] and ranks[0] == ranks[1], ranks
        return outputs
    finally:
        runtime.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=int(os.environ.get("DEVICE_ID", "0")))
    args = parser.parse_args()
    size = int(os.environ.get("WORLD_SIZE", 1))
    if size not in (1, 2):
        raise ValueError("expected one local worker or two TP ranks")
    device = args.device + int(os.environ.get("LOCAL_RANK", 0))
    torch.npu.set_device(device)
    if size == 2:
        dist.init_process_group(backend="gloo")
    rank = dist.get_rank() if size == 2 else 0
    try:
        with tempfile.TemporaryDirectory(prefix="glm52_session_") as tmp:
            config = random_ckpt.configuration(None, 1, False)
            config.update(vocab_size=4096, num_nextn_predict_layers=0)
            checkpoint = random_ckpt.generate(Path(tmp), config, seed=17)
            params = (checkpoint, f"npu:{device}", rank, size)
            baseline = _decode(*params, rebind=False)
            rebound = _decode(*params, rebind=True)
            for got, expected in zip(rebound, baseline, strict=True):
                torch.testing.assert_close(got, expected, atol=0, rtol=0)
        print(f"[PASS] GLM5.2 TP{size} rank {rank} decode reuse and KV isolation", flush=True)
    finally:
        if size == 2:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
