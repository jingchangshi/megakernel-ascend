# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Perf script for alltoallv-gmm-udma.py (UDMA AllToAllV-GMM).

Correctness path lives in tutorials/ascend/alltoallv-gmm-udma.py;
this script re-uses its kernel and reference functions and only adds event
timing.  Two UDMA-specific constraints are preserved from the tutorial: the
torch_npu reference is timed before ``aclshmem_init`` (HCCL collectives are
unusable once UDMA starts), and every cross-rank sync after init goes through
the TCPStore ``host_barrier`` instead of ``dist.barrier``.

    ASCEND_RT_VISIBLE_DEVICES=0,1 \
    HCCL_NPU_SOCKET_PORT_RANGE=auto ASH_MASTER_PORT=28980 \
    torchrun --standalone --nproc_per_node=2 \
      python/triton_dist/test/ascend/alltoallv-gmm-udma.py
"""

import itertools
import json
import os
import statistics

import torch
import torch_npu
import shmem as ash
import torch.distributed as dist

from prof import run_options, perf_enabled, verify_enabled, load_tutorial, prof

tut = load_tutorial("alltoallv-gmm-udma")


def main() -> None:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    os.environ.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "auto")
    tut.require_udma_device(local_rank)
    dist.init_process_group("hccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    # Create the HCCL communicator before ACLSHMEM.  No HCCL collective may be
    # submitted after ACLSHMEM UDMA begins.
    dist.barrier(device_ids=[local_rank])
    store = tut.host_store()
    m = int(os.environ.get("TRITON_M", 64))
    k = int(os.environ.get("TRITON_K", 128))
    n = int(os.environ.get("TRITON_N", 128))
    experts_per_rank = int(os.environ.get("TRITON_EXPERTS_PER_RANK", 2))
    dispatch_block_m, dispatch_block_k, gmm_block_m, gmm_block_n, gmm_block_k = (
        tut._effective_tiles(m, k, n)
    )
    warmup = int(os.environ.get("ASCEND_PROFILE_WARMUP", 3))
    iterations = int(os.environ.get("ASCEND_PROFILE_ITERS", 10))
    validation_iterations = int(os.environ.get("TRITON_VALIDATION_ITERS", 1))
    sparse = os.environ.get("TRITON_SPARSE", "1") == "1"
    route_modes = tuple(
        value.strip()
        for value in os.environ.get("TRITON_ROUTE_MODES", "random").split(",")
        if value.strip()
    )
    if len(route_modes) != 1:
        raise ValueError(
            "TRITON_ROUTE_MODES must contain exactly one mode when running the perf script"
        )
    route_mode = route_modes[0]
    if (
        min(
            m,
            k,
            n,
            experts_per_rank,
            dispatch_block_m,
            dispatch_block_k,
            gmm_block_m,
            gmm_block_n,
            gmm_block_k,
        )
        <= 0
    ):
        raise ValueError("shape and block-size variables must be positive")
    if validation_iterations < 0:
        raise ValueError("TRITON_VALIDATION_ITERS must be non-negative")
    if verify_enabled():
        validation_iterations = max(1, validation_iterations)
    else:
        validation_iterations = 0
    if warmup < 0:
        raise ValueError("ASCEND_PROFILE_WARMUP must be non-negative")
    if iterations <= 0:
        raise ValueError("ASCEND_PROFILE_ITERS must be positive")

    grouped_input: torch.Tensor | None = None
    ready_signals: torch.Tensor | None = None
    try:
        seed = 20260811
        torch.manual_seed(seed + rank)
        weights = torch.randn((experts_per_rank, k, n), dtype=torch.float16).npu()

        def prepare_invocation(
            epoch: int,
        ) -> tuple[
            tut.RouteSample,
            tut.DispatchRoutes,
            tut.RemoteWaitRoutes,
            tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                int,
                torch.Tensor,
                torch.Tensor,
                int,
                int,
            ],
        ]:
            sample = tut.prepare_route(
                m,
                k,
                world_size,
                experts_per_rank,
                rank,
                epoch,
                route_mode,
                store,
                sparse,
            )
            dispatch_routes = tut._build_dispatch_routes(
                sample.token_counts, rank, world_size, experts_per_rank
            )
            gmm_routes, expert_groups = tut._build_grouped_gmm_routes(
                sample.token_counts, rank, world_size, experts_per_rank
            )
            remote_wait = tut._build_remote_wait_routes(
                rank, experts_per_rank, gmm_routes, expert_groups, dispatch_routes
            )
            merged_metadata = tut._build_merged_gmm_metadata(
                sample.token_counts,
                rank,
                world_size,
                experts_per_rank,
                gmm_block_m,
                dispatch_block_m,
                dispatch_routes,
            )
            return sample, dispatch_routes, remote_wait, merged_metadata

        validation_samples = []
        if validation_iterations:
            for iteration in range(validation_iterations):
                sample, dispatch_routes, remote_wait, merged_metadata = (
                    prepare_invocation(iteration)
                )
                expected = tut._reference_output(
                    sample.activations,
                    weights,
                    sample.token_counts,
                    rank,
                    world_size,
                    experts_per_rank,
                )
                validation_samples.append(
                    (sample, dispatch_routes, remote_wait, merged_metadata, expected)
                )
            torch.npu.synchronize()

        (
            performance_sample,
            performance_dispatch_routes,
            performance_remote_wait,
            performance_merged_metadata,
        ) = prepare_invocation(validation_iterations)

        # Time the HCCL torch_npu reference before ACLSHMEM UDMA starts.  HCCL
        # is still allowed here, so the default dist.barrier round applies.
        @prof(label="torch_npu_reference", warmup=warmup, iters=iterations)
        def run_reference():
            return tut._reference_output(
                performance_sample.activations,
                weights,
                performance_sample.token_counts,
                rank,
                world_size,
                experts_per_rank,
            )

        # The reference's last result doubles as the golden for the
        # post-timing correctness check; HCCL cannot run after UDMA begins.
        performance_expected = run_reference() if perf_enabled() else None
        reference_timings = run_reference.prof.times_ms if perf_enabled() else None
        torch.npu.synchronize()
        if ash.set_conf_store_tls(False, "") != 0:
            raise RuntimeError("aclshmem set_conf_store_tls failed")
        attributes = ash.InitAttr()
        attributes.my_rank = rank
        attributes.n_ranks = world_size
        ready_signal_bytes = (
            world_size
            * tut.SIGNAL_STRIDE
            * torch.tensor([], dtype=tut.SIGNAL_DTYPE).element_size()
        )
        attributes.local_mem_size = tut.symmetric_memory_size(
            world_size, m, k, extra_bytes=ready_signal_bytes
        )
        address = os.environ.get("ASH_MASTER_ADDR", "") or os.environ.get(
            "MASTER_ADDR", "127.0.0.1"
        )
        port = os.environ.get("ASH_MASTER_PORT", "28980")
        attributes.ip_port = f"tcp://{address}:{port}"
        attributes.option_attr.data_op_engine_type = ash.OpEngineType.UDMA
        if rank == 0:
            print(
                f"ALLTOALLV_GMM_LOCAL_MEM_SIZE_BYTES={attributes.local_mem_size}",
                flush=True,
            )
        if ash.aclshmem_init(attributes) != 0:
            raise RuntimeError("aclshmem_init failed for UDMA")
        grouped_input = ash.aclshmem_create_tensor(
            [world_size * m, k], dtype=torch.float16, device_id=local_rank
        )
        ready_signals = ash.aclshmem_create_tensor(
            [world_size * tut.SIGNAL_STRIDE],
            dtype=tut.SIGNAL_DTYPE,
            device_id=local_rank,
        )
        output = torch.empty((world_size * m, n), dtype=torch.float16).npu()
        tail_guard = tut.OutputTailGuard.create(world_size * m)

        def invoke(
            activations: torch.Tensor,
            dispatch_routes: tut.DispatchRoutes,
            remote_wait: tut.RemoteWaitRoutes,
            merged_metadata: tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                int,
                torch.Tensor,
                torch.Tensor,
                int,
                int,
            ],
        ) -> torch.Tensor:
            tut.launch_alltoallv_gmm_udma(
                activations,
                weights,
                ready_signals,
                grouped_input,
                output,
                rank,
                world_size,
                dispatch_block_m,
                dispatch_block_k,
                gmm_block_m,
                gmm_block_n,
                gmm_block_k,
                routes=dispatch_routes,
                remote_wait=remote_wait,
                tail_guard=tail_guard,
                merged_metadata=merged_metadata,
            )
            return output

        def reset_ready_signals() -> None:
            if ready_signals is None:
                raise RuntimeError("ready signal buffer is unavailable")
            tut._clear_ready_signals(ready_signals)
            torch.npu.synchronize()

        # host_barrier keys persist in the TCPStore, so every round needs a
        # fresh tag; a reused key would let a fast rank read a stale "1" and
        # pass the barrier early.
        barrier_round = itertools.count()

        def udma_barrier() -> None:
            tut.host_barrier(
                store, f"prof_kernel_{next(barrier_round)}", rank, world_size
            )

        if validation_iterations:
            for iteration, (
                sample,
                dispatch_routes,
                remote_wait,
                merged_metadata,
                expected,
            ) in enumerate(validation_samples):
                reset_ready_signals()
                tut.host_barrier(
                    store,
                    f"ready_signal_reset_validation_{iteration}",
                    rank,
                    world_size,
                )
                actual = invoke(
                    sample.activations, dispatch_routes, remote_wait, merged_metadata
                )
                torch.npu.synchronize()
                if expected is None:
                    raise RuntimeError("torch_npu reference output is unavailable")
                tut.validate_against_torch_npu(
                    store, f"validation_{iteration}", actual, expected, rank, world_size
                )
                tut.host_barrier(
                    store, f"validation_done_{iteration}", rank, world_size
                )
                if rank == 0:
                    print(
                        f"AllToAllV-GMM UDMA verification iteration {iteration + 1}/{validation_iterations} passed",
                        flush=True,
                    )

        if not perf_enabled():
            return

        # The first warmup round carries Triton compile time; time it with
        # events outside the @prof record, after the mandatory signal reset.
        first_warmup_start = torch.npu.Event(enable_timing=True)
        first_warmup_end = torch.npu.Event(enable_timing=True)
        first_warmup_ms = 0.0
        if warmup > 0:
            reset_ready_signals()
            tut.host_barrier(store, "first_warmup", rank, world_size)
            first_warmup_start.record()
            invoke(
                performance_sample.activations,
                performance_dispatch_routes,
                performance_remote_wait,
                performance_merged_metadata,
            )
            first_warmup_end.record()
            torch.npu.synchronize()
            first_warmup_ms = first_warmup_start.elapsed_time(first_warmup_end)

        @prof(
            label="alltoallv_gmm_udma",
            warmup=max(warmup - 1, 0),
            iters=iterations,
            prepare=reset_ready_signals,
            barrier=udma_barrier,
        )
        def run_kernel():
            return invoke(
                performance_sample.activations,
                performance_dispatch_routes,
                performance_remote_wait,
                performance_merged_metadata,
            )

        run_kernel()
        triton_timings = run_kernel.prof.times_ms

        if verify_enabled():
            # Correctness check after timing: fresh kernel round on the timed
            # snapshot, validated against the golden captured before init.
            reset_ready_signals()
            tut.host_barrier(store, "post_timing_reset", rank, world_size)
            actual = invoke(
                performance_sample.activations,
                performance_dispatch_routes,
                performance_remote_wait,
                performance_merged_metadata,
            )
            torch.npu.synchronize()
            tut.validate_against_torch_npu(
                store, "post_timing", actual, performance_expected, rank, world_size
            )
            if rank == 0:
                print(
                    "AllToAllV-GMM UDMA perf post-timing correctness check passed",
                    flush=True,
                )

        rounds = tut.gather_timings(
            store, "triton_timings", triton_timings, rank, world_size
        )
        reference_rounds = tut.gather_timings(
            store, "torch_npu_timings", reference_timings, rank, world_size
        )
        if rank != 0:
            return
        round_maxima = [max(values) for values in rounds]
        reference_maxima = [max(values) for values in reference_rounds]
        triton_median = statistics.median(round_maxima)
        torch_npu_median = statistics.median(reference_maxima)
        print(
            f"ALLTOALLV_GMM_UDMA_RESULT median_max={triton_median:.4f} ms rounds={round_maxima}",
            flush=True,
        )
        print(
            f"ALLTOALLV_GMM_TORCH_NPU_RESULT median_max={torch_npu_median:.4f} ms",
            flush=True,
        )
        speedup = torch_npu_median / triton_median
        print(f"ALLTOALLV_GMM_TORCH_NPU_SPEEDUP={speedup:.4f}x", flush=True)
        print(f"ALLTOALLV_GMM_FIRST_WARMUP={first_warmup_ms:.4f} ms", flush=True)
        benchmark_report = {
            "raw_timings_ms": rounds,
            "kernel": {
                "median_max_ms": triton_median,
                "round_maxima_ms": round_maxima,
            },
            "torch_npu": {
                "median_max_ms": torch_npu_median,
                "round_maxima_ms": reference_maxima,
            },
            "speedup": speedup,
            "first_warmup_ms": first_warmup_ms,
        }
        benchmark_output = os.environ.get("TRITON_BENCHMARK_JSON", "")
        if benchmark_output:
            with open(benchmark_output, "w", encoding="utf-8") as result_file:
                json.dump(benchmark_report, result_file, indent=2)
                result_file.write("\n")
    finally:
        if ready_signals is not None:
            ash.aclshmem_free_tensor(ready_signals)
        if grouped_input is not None:
            ash.aclshmem_free_tensor(grouped_input)
        ash.aclshmem_finalize()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    run_options()
    main()
