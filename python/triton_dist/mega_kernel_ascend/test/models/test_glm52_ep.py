"""Run GLM5.2 expert parallelism through the Triton-distributed runtime.

Run with torchrun, one process per EP rank::

    torchrun --standalone --nproc-per-node=2 \
        python .../test_glm52_ep.py \
        --model-path /path/to/checkpoint --ep-size 2 \
        --layers 4 --tokens 8 \
        --request runs/blade_ep2/request.pt \
        --out-dir runs/td_ep2

This script only runs TD EP and writes ``rank_{r}/final_hidden.pt`` and
``rank_{r}/logits.pt`` (plus ``decode_<step>_*.pt`` when ``--decode-steps`` is
nonzero).  It does not read reference outputs or compare results.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import sys
import time

ROOT = Path(__file__).resolve().parents[5]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


try:
    from .glm5_2_blockrt_runner import _batch as _blockrt_batch
except ImportError:
    from glm5_2_blockrt_runner import _batch as _blockrt_batch


def _port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


_BLOCK_SIZE = 128


def _make_request(args, checkpoint: dict) -> dict:
    import torch

    rope_dim = int(checkpoint["qk_rope_head_dim"])
    params = checkpoint.get("rope_parameters") or {
        "rope_type": "default", "rope_theta": 1000000
    }
    if params.get("rope_type", "default") != "default":
        raise ValueError("scaled RoPE is not supported by this test script")
    theta = float(params.get("rope_theta", 1000000))
    inv = 1.0 / (theta ** (torch.arange(0, rope_dim, 2).float() / rope_dim))
    angles = torch.arange(args.capacity).float()[:, None] * inv[None, :]
    rope = {
        "sin": angles.sin().repeat(1, 2).bfloat16(),
        "cos": angles.cos().repeat(1, 2).bfloat16(),
        "index_rope": torch.cat((angles.cos(), angles.sin()), dim=-1).bfloat16(),
    }
    ids = torch.full((args.tokens,), args.token_id, dtype=torch.int32)
    positions = torch.arange(args.tokens, dtype=torch.int64)
    decode_ids = torch.full(
        (int(args.decode_steps),), int(args.token_id), dtype=torch.int32)
    return {"input_ids": ids, "positions": positions, "rope": rope,
            "decode_token_ids": decode_ids}


def _load_request(args, checkpoint: dict) -> dict:
    import torch
    if args.request is not None:
        request = torch.load(args.request, map_location="cpu", weights_only=True)
    else:
        request = _make_request(args, checkpoint)
    ids = request["input_ids"]
    positions = request["positions"]
    if ids.ndim != 1 or positions.shape != ids.shape:
        raise ValueError("request input_ids/positions must be matching 1-D tensors")
    rope = request["rope"]
    for name in ("sin", "cos", "index_rope"):
        if name not in rope:
            raise ValueError(f"request is missing rope table {name!r}")
    decode_ids = request.get("decode_token_ids")
    if decode_ids is None:
        decode_ids = torch.full(
            (int(args.decode_steps),), int(args.token_id), dtype=torch.int32)
    elif not isinstance(decode_ids, torch.Tensor) or decode_ids.ndim != 1:
        raise ValueError("request decode_token_ids must be a 1-D tensor")
    else:
        decode_ids = decode_ids.to(dtype=torch.int32)
        if int(args.decode_steps) > int(decode_ids.numel()):
            padding = int(args.decode_steps) - int(decode_ids.numel())
            decode_ids = torch.cat((
                decode_ids,
                torch.full((padding,), int(args.token_id), dtype=torch.int32),
            ))
    request["decode_token_ids"] = decode_ids[:int(args.decode_steps)].clone()
    return request


def _decode_batch(template, request: dict, batch_cls, device, position: int):
    import torch

    pos = int(position)
    rope = request["rope"]
    if pos >= int(rope["sin"].shape[0]):
        raise ValueError("position exceeds request RoPE table length")
    length = pos + 1
    blocks = max(1, (length + _BLOCK_SIZE - 1) // _BLOCK_SIZE)
    position_cpu = torch.tensor([pos], dtype=torch.int64)
    return batch_cls(
        sin_cos_cache=None,
        k_cache=template.k_cache,
        v_cache=template.v_cache,
        num_blocks=blocks,
        block_tables=torch.arange(
            blocks, dtype=torch.int32, device=device).reshape(1, blocks),
        slot_mapping=torch.tensor([[pos]], dtype=torch.int64, device=device),
        q_seq_len=torch.tensor([1], dtype=torch.int32, device=device),
        kv_seq_len=torch.tensor([length], dtype=torch.int32, device=device),
        num_tokens=1,
        mask=None,
        mask_type=1,
        mla_sin_cache=rope["sin"].index_select(
            0, position_cpu).to(device).contiguous(),
        mla_cos_cache=rope["cos"].index_select(
            0, position_cpu).to(device).contiguous(),
        index_rope_positions=position_cpu.to(device=device),
        index_cos_sin_cache=template.index_cos_sin_cache,
        index_k_buffer=template.index_k_buffer,
        index_k_scale_buffer=template.index_k_scale_buffer,
    )


def _update_decode_batch(info, request: dict, position: int, device):
    import torch

    rope = request["rope"]
    pos = int(position)
    if pos >= int(rope["sin"].shape[0]):
        raise ValueError("position exceeds request RoPE table length")
    position_cpu = torch.tensor([pos], dtype=torch.int64)
    info.slot_mapping.copy_(
        torch.tensor([[pos]], dtype=torch.int64, device=device))
    info.q_seq_len.copy_(torch.tensor([1], dtype=torch.int32, device=device))
    info.kv_seq_len.copy_(
        torch.tensor([pos + 1], dtype=torch.int32, device=device))
    info.index_rope_positions.copy_(position_cpu.to(device=device))
    info.mla_sin_cache.copy_(
        rope["sin"].index_select(0, position_cpu).to(device).contiguous())
    info.mla_cos_cache.copy_(
        rope["cos"].index_select(0, position_cpu).to(device).contiguous())


def _device_timed_call(torch, call, *, enabled=True):
    event_type = getattr(torch.npu, "Event", None) if enabled else None
    if event_type is not None:
        begin = event_type(enable_timing=True)
        end = event_type(enable_timing=True)
        begin.record()
    elif enabled:
        started = time.perf_counter()
    value = call()
    if event_type is not None:
        end.record()
    torch.npu.synchronize()
    if event_type is not None:
        elapsed, source = begin.elapsed_time(end) / 1000.0, "npu_event"
    elif enabled:
        elapsed, source = time.perf_counter() - started, "host_fallback"
    else:
        elapsed, source = None, None
    return value, elapsed, source


class _Performance:
    def __init__(self, kind, rank, ep_size, device, output, started, enabled=True):
        self.kind, self.rank, self.ep_size = kind, rank, ep_size
        self.device, self.output, self.started = device, output, started
        self.enabled = enabled
        self.calls = []
        self.setup_s = None
        self.inference_loop_s = None

    def record(self, elapsed_s, phase, step, cache_reused, *, rows, timing_source):
        if not self.enabled:
            return
        self.calls.append(dict(
            phase=phase,
            step=step,
            elapsed_s=elapsed_s,
            cache_reused=bool(cache_reused),
            rows=rows,
            timing_source=timing_source,
        ))

    def save(self):
        if not self.enabled:
            return
        import json
        import resource
        import torch

        def peak(name):
            function = getattr(torch.npu, name, None)
            return int(function(self.device)) if function is not None else None

        (self.output / "performance.json").write_text(json.dumps(dict(
            version=2,
            kind=self.kind,
            rank=self.rank,
            ep_size=self.ep_size,
            device=str(self.device),
            setup_s=self.setup_s,
            inference_loop_s=self.inference_loop_s,
            worker_before_cleanup_s=time.perf_counter() - self.started,
            calls=self.calls,
            npu_peak_allocated_bytes=peak("max_memory_allocated"),
            npu_peak_reserved_bytes=peak("max_memory_reserved"),
            host_peak_rss_bytes=int(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
        ), indent=2), encoding="utf-8")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path,
                        default=Path(os.environ["GLM52_MODEL_PATH"])
                        if os.environ.get("GLM52_MODEL_PATH") else None,
                        required=not bool(os.environ.get("GLM52_MODEL_PATH")))
    parser.add_argument("--ep-size", type=int, default=None)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--decode-steps", type=int, default=0)
    parser.add_argument("--token-id", type=int, default=1)
    parser.add_argument("--capacity", type=int, default=6144)
    parser.add_argument("--device-id", type=int, default=0,
                        help="first NPU device; rank r uses device-id + local rank")
    parser.add_argument("--hardware", default="950")
    parser.add_argument(
        "--performance", action=argparse.BooleanOptionalAction, default=True,
        help="collect per-rank NPU event timings and memory statistics")
    parser.add_argument("--request", type=Path, default=None,
                        help="request.pt produced by test_glm52_ep_blade.py")
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    if args.model_path is None:
        raise SystemExit("--model-path or GLM52_MODEL_PATH is required")
    if args.layers <= 0 or args.tokens <= 0 or args.capacity <= 0:
        raise SystemExit("layers, tokens and capacity must be positive")
    if args.decode_steps < 0:
        raise SystemExit("decode-steps must be nonnegative")
    worker_started = time.perf_counter()

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    ep_size = world if args.ep_size is None else int(args.ep_size)
    if ep_size != world:
        raise SystemExit(
            f"--ep-size={ep_size} must match torchrun WORLD_SIZE={world}"
        )
    if rank < 0 or rank >= ep_size:
        raise SystemExit(f"invalid RANK={rank} for ep_size={ep_size}")
    device_id = int(args.device_id) + local_rank
    device = f"npu:{device_id}"

    import torch
    import torch_npu
    import torch.distributed as dist
    from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import (
        ForwardBatchInfo,
        Glm52TargetRuntime,
    )
    from triton_dist.mega_kernel_ascend.models_blade.target import TargetSpec

    torch.npu.set_device(device_id)
    if args.performance:
        reset_peak = getattr(torch.npu, "reset_peak_memory_stats", None)
        if reset_peak is not None:
            reset_peak(device)
    checkpoint_config = json.loads(
        (args.model_path / "config.json").read_text(encoding="utf-8")
    )
    if args.layers > int(checkpoint_config["num_hidden_layers"]):
        raise ValueError("--layers exceeds checkpoint num_hidden_layers")
    request = _load_request(args, checkpoint_config)
    args.out_dir = args.out_dir.expanduser().resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    dist.init_process_group(
        "hccl",
        init_method="env://" if world > 1 else f"tcp://127.0.0.1:{_port()}",
        rank=rank,
        world_size=world,
    )
    runtime = None
    ep_shmem_arena = None
    try:
        if world > 1:
            from triton_dist.mega_kernel_ascend.models_blade.runtime import SymmetricShmemArena

            ep_shmem_arena = SymmetricShmemArena.create_aclshmem(rank, ep_size, device)
        runtime = Glm52TargetRuntime.from_checkpoint(
            str(args.model_path),
            target=TargetSpec.from_name(args.hardware),
            layers=int(args.layers),
            tp_size=1,
            tp_rank=0,
            ep_size=ep_size,
            ep_rank=rank,
            device=device,
            rope_tables=request["rope"],
            shmem_heap=ep_shmem_arena,
            cache_dir=str(args.out_dir / "exports"),
        )
        batch_config = dict(checkpoint_config)
        batch_config["num_hidden_layers"] = int(args.layers)
        batch_request = {
            "input_ids": request["input_ids"],
            "positions": request["positions"],
            "sin": request["rope"]["sin"],
            "cos": request["rope"]["cos"],
            "index_rope": request["rope"]["index_rope"],
        }
        info, ids, positions = _blockrt_batch(
            batch_config, batch_request, ForwardBatchInfo, device)
        rank_dir = args.out_dir / f"rank_{rank}"
        rank_dir.mkdir(parents=True, exist_ok=True)
        performance = _Performance(
            "td", rank, ep_size, device, rank_dir, worker_started,
            enabled=args.performance)
        outputs_meta = {}

        def current_hidden(step_logits):
            del step_logits
            if "final_hidden" not in runtime.last_outputs:
                raise KeyError("target runtime output contract violated: missing 'final_hidden'")
            return runtime.last_outputs["final_hidden"]

        def current_graph():
            return getattr(runtime, "last_prepared_image", None)

        def save_outputs(prefix, step_logits, step_hidden):
            logits_name = f"{prefix}_logits" if prefix else "logits"
            hidden_name = f"{prefix}_final_hidden" if prefix else "final_hidden"
            torch.save(step_logits.detach().cpu(), rank_dir / f"{logits_name}.pt")
            torch.save(step_hidden.detach().cpu(), rank_dir / f"{hidden_name}.pt")
            outputs_meta[hidden_name] = {
                "shape": list(step_hidden.shape),
                "dtype": str(step_hidden.dtype),
            }
            outputs_meta[logits_name] = {
                "shape": list(step_logits.shape),
                "dtype": str(step_logits.dtype),
            }

        def forward_prefill():
            return runtime.forward_batch(ids, positions, info=info)

        performance.setup_s = time.perf_counter() - worker_started
        inference_started = time.perf_counter()
        with torch.no_grad():
            if args.performance:
                _, _, _ = _device_timed_call(
                    torch, forward_prefill, enabled=False)
                print(f"[PREFILL_PREPARED] rank={rank}/{ep_size}", flush=True)
            prev_graph = current_graph()
            logits, elapsed_s, source = _device_timed_call(
                torch, forward_prefill, enabled=args.performance)
            performance.record(
                elapsed_s, "prefill", 0,
                prev_graph is not None and current_graph() is prev_graph,
                rows=int(ids.numel()), timing_source=source)
            save_outputs("", logits, current_hidden(logits))
            decode_steps = int(args.decode_steps)
            decode_ids = request["decode_token_ids"]
            if decode_steps:
                if int(request["input_ids"].numel()) == 1:
                    runtime.clear_target_graph_cache()
                start_position = int(request["positions"].max().item()) + 1
                decode_info = None
                decode_ids_dev = torch.empty(
                    (1,), dtype=torch.int32, device=device)
                decode_positions_dev = torch.empty(
                    (1,), dtype=torch.int64, device=device)
                for step in range(decode_steps):
                    position = start_position + step
                    blocks = max(
                        1, (position + 1 + _BLOCK_SIZE - 1) // _BLOCK_SIZE)
                    if (decode_info is None
                            or int(decode_info.num_blocks) != blocks):
                        decode_info = _decode_batch(
                            info, request, ForwardBatchInfo, device, position)
                    decode_ids_dev.copy_(
                        decode_ids[step:step + 1].to(
                            device=device, dtype=torch.int32))
                    decode_positions_dev.copy_(
                        torch.tensor([position], dtype=torch.int64,
                                     device=device))
                    _update_decode_batch(decode_info, request, position, device)
                    prev_graph = current_graph()
                    logits, elapsed_s, source = _device_timed_call(
                        torch,
                        lambda: runtime.forward_batch(
                            decode_ids_dev, decode_positions_dev,
                            info=decode_info),
                        enabled=args.performance)
                    performance.record(
                        elapsed_s, "decode", step + 1,
                        prev_graph is not None and current_graph() is prev_graph,
                        rows=1, timing_source=source)
                    save_outputs(
                        f"decode_{step}", logits, current_hidden(logits))

        performance.inference_loop_s = time.perf_counter() - inference_started
        performance.save()
        if args.performance:
            prefill = next(
                (call for call in performance.calls
                 if call["phase"] == "prefill"), None)
            decode = [call for call in performance.calls
                      if call["phase"] == "decode"]
            prefill_ms = round(prefill["elapsed_s"] * 1000, 3) if prefill else None
            print(
                f"[td_ep][perf] rank={rank}/{ep_size} "
                f"prefill_ms={prefill_ms} "
                f"decode_ms={[round(c['elapsed_s'] * 1000, 3) for c in decode]}",
                flush=True)

        metadata = {
            "kind": "td_ep_result",
            "rank": rank,
            "ep_size": ep_size,
            "layers": int(args.layers),
            "tokens": int(request["input_ids"].numel()),
            "decode_steps": int(args.decode_steps),
            "model_path": str(args.model_path),
            "outputs": outputs_meta,
        }
        (rank_dir / "manifest.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        if rank == 0:
            manifest = dict(metadata)
            manifest["kind"] = "td_ep_result"
            manifest["ranks"] = ep_size
            (args.out_dir / "manifest.json").write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )
        if world > 1:
            dist.barrier()
        print(
            f"[td_ep] rank={rank}/{ep_size} layers={args.layers} "
            f"tokens={request['input_ids'].numel()} "
            f"decode={args.decode_steps} out={args.out_dir}",
            flush=True,
        )
    finally:
        if runtime is not None:
            runtime.close()
        if ep_shmem_arena is not None:
            ep_shmem_arena.close()
        if dist.is_initialized():
            dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
