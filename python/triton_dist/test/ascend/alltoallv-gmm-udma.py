# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

# OMP_NUM_THREADS=1 ASH_MASTER_PORT=29681 torchrun --standalone --nproc_per_node=4 python/triton_dist/test/ascend/alltoallv-gmm-udma.py --mode=both --case=full



import csv
import gc
import os
import statistics
import warnings
from pathlib import Path
from types import SimpleNamespace


import shmem as ash
import torch
import torch.distributed as dist
import torch_npu
from triton.backends.ascend.driver import NPUUtils

from prof import (
    ProfRecord,
    check_all_ranks_close,
    distributed_max_times,
    load_tutorial,
    perf_enabled,
    prof,
    prof_report,
    run_options,
    select_cases,
    verify_enabled,
)

tut = load_tutorial("alltoallv-gmm-udma")


# Fixed scheduling exceptions validated with two experts per rank on 4/8 devices. Other world sizes use the same policy; they need independent device validation.
SWIZZLE_OFFSETS = {
    (896, 45056, 4608): 0,
    (1024, 16384, 13696): 2,
    (1024, 17152, 13056): 2,
    (2688, 17152, 7168): 8,
    (8192, 8192, 2752): 2,
}


def select_swizzle_offset(case, experts_per_rank, route, epoch, sparse):
    """Select a fixed offset before launch, never search or time candidates."""
    if (experts_per_rank, route, epoch, int(sparse)) == (2, "random", 1, 1):
        return SWIZZLE_OFFSETS.get(tuple(case), 7)
    return 7


def _effective_tiles(m: int, k: int, n: int) -> tuple[int, int, int, int, int]:
    """Return the fixed dispatch M/K and GEMM M/N/K configuration."""
    if min(m, k, n) <= 0:
        raise ValueError("M/K/N must be positive")
    return 128, 256, 128, 256, 128


def read_test_cases():
    """Read local M/K/N values in CSV order, or select one environment shape."""
    if any(name in os.environ for name in ("TRITON_M", "TRITON_K", "TRITON_N")):
        cases = [
            tuple(
                int(os.environ.get(name, default))
                for name, default in (
                    ("TRITON_M", "64"),
                    ("TRITON_K", "128"),
                    ("TRITON_N", "128"),
                )
            )
        ]
    else:
        path = Path(__file__).with_name("alltoallv-gmm-udma-case.csv")
        with path.open(newline="", encoding="utf-8") as stream:
            cases = [
                tuple(int(row[name]) for name in ("M", "K", "N"))
                for row in csv.DictReader(stream)
            ]
    if not cases or any(min(case) <= 0 for case in cases):
        raise ValueError("test cases must contain positive M/K/N dimensions")
    return cases


def run_reference_case(options, sample, weights, rank, world_size):
    """Return the HCCL golden for verification and per-round reference timings."""

    @prof(label="torch_npu_alltoallv_gmm")
    def run_reference():
        return tut._reference_output(
            sample.activations,
            weights,
            sample.token_counts,
            rank,
            world_size,
            options.experts_per_rank,
        )

    expected = run_reference()
    if not perf_enabled():
        return expected, None
    reference_times = distributed_max_times(run_reference.prof.times_ms).tolist()
    return expected if verify_enabled() else None, reference_times


def run_test_case(
    options,
    case,
    route,
    sample,
    weights,
    rank,
    world_size,
    input_buffer,
    ready_signals,
    reference_times,
    expected,
    ncore,
):
    """Reuse symmetric buffers; reset signals outside the profiled invocation."""
    m, k, n = case
    tiles = _effective_tiles(*case)
    swizzle_offset = select_swizzle_offset(
        case, options.experts_per_rank, route, options.epoch, options.sparse
    )
    dispatch, metadata = tut._prepare_dispatch(options, sample, rank, world_size, tiles)
    grouped_input = input_buffer[: world_size * m * k].view(world_size * m, k)
    output = torch.empty(
        (world_size * m, n), dtype=torch.float16, device=sample.activations.device
    )
    output[metadata.valid_rows:].zero_()
    if verify_enabled():
        output[:metadata.valid_rows].fill_(float("nan"))
        grouped_input.fill_(float("nan"))

    def invoke():
        tut.launch_alltoallv_gmm_udma(
            sample.activations,
            weights,
            ready_signals,
            grouped_input,
            output,
            rank,
            world_size,
            *tiles,
            routes=dispatch,
            metadata=metadata,
            ncore=ncore,
            swizzle_offset=swizzle_offset,
        )
        return output

    def reset_signals():
        tut._clear_ready_signals(ready_signals)
        torch.npu.synchronize()

    @prof(
        label="alltoallv_gmm_udma",
        prepare=reset_signals,
    )
    def run_kernel():
        return invoke()

    actual = run_kernel()
    if verify_enabled():
        check_all_ranks_close(
            actual,
            expected,
            rtol=2**-8,
            atol=2**-8,
            context=f"AllToAllV-GMM {case} route={route}",
        )
    if not perf_enabled():
        return None

    kernel_times = distributed_max_times(run_kernel.prof.times_ms).tolist()
    # prof_report's means are computed from per-round rank maxima for both paths.
    run_kernel.prof = ProfRecord(run_kernel.prof.label, kernel_times)
    reference = SimpleNamespace(
        prof=ProfRecord("torch_npu_alltoallv_gmm", reference_times)
    )
    prof_report(reference, run_kernel, context=f"M={m} K={k} N={n} route={route}")
    kernel_median = statistics.median(kernel_times)
    reference_median = statistics.median(reference_times)
    report = {
        "route": route,
        "speedup": reference_median / kernel_median,
    }
    if rank == 0:
        print(
            f"MEDIAN_TIMING kernel={kernel_median:.4f}ms "
            f"golden={reference_median:.4f}ms speedup={report['speedup']:.4f}x",
            flush=True,
        )
    return report


def main():
    options = tut.case_options()
    cases = select_cases(
        [(case, route) for case in read_test_cases() for route in options.routes]
    )
    for case, _ in cases:
        _effective_tiles(*case)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    ncore = NPUUtils().get_aicore_num()
    os.environ.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "auto")
    tut.require_udma_device(local_rank)
    dist.init_process_group("hccl")
    reports = []
    try:
        rank, world_size = dist.get_rank(), dist.get_world_size()
        dist.barrier()
        if rank == 0:
            print(f"[CONFIG] ranks={world_size} cases={len(cases)}", flush=True)
        torch.npu.synchronize()
        torch.npu.empty_cache()
        dist.barrier()
        max_elements = max(world_size * case[0] * case[1] for case, _ in cases)
        input_buffer, ready_signals = tut.shmem_init(
            local_rank, rank, world_size, max_elements
        )
        try:
            for index, (case, route) in enumerate(cases):
                if rank == 0:
                    print(
                        f"[REFERENCE {index + 1}/{len(cases)}] {case} route={route}",
                        flush=True,
                    )
                # Both implementations read these inputs without modifying them.
                sample, weights = tut._prepare_inputs(
                    options,
                    case,
                    route,
                    rank,
                    world_size,
                )
                expected, reference_times = run_reference_case(
                    options,
                    sample,
                    weights,
                    rank,
                    world_size,
                )
                # Collect the reference profiler wrapper; keep shared inputs and the golden alive until kernel verification completes.
                gc.collect()
                torch.npu.synchronize()
                dist.barrier()
                if rank == 0:
                    print(
                        f"[KERNEL {index + 1}/{len(cases)}] {case} route={route}",
                        flush=True,
                    )
                report = run_test_case(
                    options,
                    case,
                    route,
                    sample,
                    weights,
                    rank,
                    world_size,
                    input_buffer,
                    ready_signals,
                    reference_times,
                    expected,
                    ncore,
                )
                del expected, sample, weights
                if report is not None:
                    reports.append(report)
                gc.collect()
                torch.npu.synchronize()
                dist.barrier()
                if rank == 0:
                    status = "PASS" if verify_enabled() else "COMPLETE"
                    print(f"[{status}] {case} route={route}", flush=True)
            if rank == 0:
                for route in options.routes:
                    ratios = [r["speedup"] for r in reports if r["route"] == route]
                    if ratios:
                        print(
                            f"[SUMMARY] route={route} cases={len(ratios)} arithmetic_mean_torch_speedup={statistics.mean(ratios):.4f} faster_than_torch={sum(r > 1 for r in ratios)}",
                            flush=True,
                        )
                print(f"[DONE] Completed {len(cases)} cases", flush=True)
        finally:
            torch.npu.synchronize()
            ash.aclshmem_free_tensor(ready_signals)
            ash.aclshmem_free_tensor(input_buffer)
            ash.aclshmem_finalize()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    run_options()
    main()
