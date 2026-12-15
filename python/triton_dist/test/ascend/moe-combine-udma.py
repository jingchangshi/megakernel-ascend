# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Full-recipe performance harness for the Ascend UDMA MoE Combine operator.

Examples (four ranks):
    torchrun --standalone --nproc-per-node=4 moe-combine-udma.py --mode verify
    torchrun --standalone --nproc-per-node=4 moe-combine-udma.py --mode both

Multi-buffer and multi-QP routing share the tutorial's environment variables
(MOE_BUFFER_NUM, QP_NUM, QP_SET_NET_LAYER, QP_NET_LAYERS, INTRA_NODE_QP_NUM,
INTER_NODE_QP_NUM, INTER_FRAME_QP_NUM, NODES_PER_FRAME).
"""

import os
import statistics

import torch
import torch.distributed as dist

from prof import (
    distributed_max_times,
    load_tutorial,
    perf_enabled,
    prof,
    run_options,
    select_cases,
    timing_stats,
    verify_enabled,
)

WARMUP = int(
    os.environ.get("MOE_PROFILE_WARMUP", os.environ.get("ASCEND_PROFILE_WARMUP", "5"))
)
ITERS = int(
    os.environ.get("MOE_PROFILE_ITERS", os.environ.get("ASCEND_PROFILE_ITERS", "50"))
)

if WARMUP < 0:
    raise ValueError(f"MOE_PROFILE_WARMUP must be >= 0, got {WARMUP}")
if ITERS <= 0:
    raise ValueError(f"MOE_PROFILE_ITERS must be > 0, got {ITERS}")


def select_waves(n: int, d: int, experts: int, world_size: int, local_ranks: int) -> int:
    """Select pipeline wave count by per-rank payload (N * D), topology, and bucket count."""
    # Single-rank or tiny token counts cannot amortize wave-cut and per-wave signal overhead.
    if world_size < 2 or n < 256:
        return 1
    # Scale overlap waves with per-rank output elements (N * D) to balance UDMA PUT
    # granularity against comm/reduce overlap; cap inter-node runs at 6--8 waves so
    # cross-node PUTs are not fragmented too finely.
    elements = n * d
    if elements <= 2048 * 4096:
        return 2
    if elements <= 8192 * 4096:
        return 4
    if elements <= 16384 * 4096:
        return 6
    if elements <= 16384 * 12288:
        return 8 if world_size == local_ranks else 6
    return (
        (16 if world_size * experts * 16 <= n * 2 else 8)
        if world_size == local_ranks
        else 8
    )


def _make_case_executor(speedups):
    def execute(golden_recipe, candidate_recipe, case):
        timed_golden = prof(
            golden_recipe, label="moe_combine_golden", warmup=WARMUP, iters=ITERS
        )
        timed_candidate = prof(
            candidate_recipe,
            label="moe_combine_udma",
            warmup=WARMUP,
            iters=ITERS,
            prepare=getattr(candidate_recipe, "prepare", None),
        )
        golden = timed_golden()
        timed_candidate()
        if not perf_enabled():
            return golden
        golden_stats = timing_stats(distributed_max_times(timed_golden.prof.times_ms))
        candidate_stats = timing_stats(
            distributed_max_times(timed_candidate.prof.times_ms)
        )
        speedup = golden_stats["mean"] / candidate_stats["mean"]

        if dist.get_rank() == 0:
            speedups.append(speedup)
            print(
                "EVENT_TIMING "
                f"op=moe_combine_udma route={case['route']} n={case['n']} "
                f"d={case['d']} topk={case['topk']} "
                f"local_experts={case['local_experts']} ranks={case['ranks']} "
                f"golden_ms={golden_stats['mean']:.4f} "
                f"candidate_ms={candidate_stats['mean']:.4f} speedup={speedup:.3f}x",
                flush=True,
            )
        return golden

    return execute


def main():
    tutorial = load_tutorial("moe-combine-udma")
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    torch.npu.set_device(local_rank)
    dist.init_process_group(backend="hccl", rank=rank)
    world_size = dist.get_world_size()
    print(f"[INFO] rank {local_rank}/{world_size} initialized", flush=True)
    dist.barrier()
    speedups = []
    tutorial.run(
        case_executor=_make_case_executor(speedups),
        case_selector=select_cases,
        verify=verify_enabled(),
        wave_selector=select_waves,
    )
    if rank == 0 and perf_enabled():
        if speedups:
            print(
                f"[AVERAGE] ranks={world_size} cases={len(speedups)} "
                f"mean_speedup={statistics.mean(speedups):.4f} "
                f"geomean_speedup={statistics.geometric_mean(speedups):.4f} "
                "(golden_mean/candidate_mean, max-rank timings, equal weight per shape)",
                flush=True,
            )
        else:
            print(
                "[AVERAGE] mean_speedup=N/A geomean_speedup=N/A (no timed cases)",
                flush=True,
            )


if __name__ == "__main__":
    run_options()
    main()
