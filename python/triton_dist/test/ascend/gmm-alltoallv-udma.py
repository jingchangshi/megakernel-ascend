# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""UDMA GMM-AllToAllV cases driven by gmm-alltoallv-case.csv.

The correctness path lives in tutorials/ascend/gmm-alltoallv-udma.py;
this script re-uses its one-shot kernel, route helpers, fp32 golden and the
same-semantics torch_npu reference.

    ASCEND_RT_VISIBLE_DEVICES=0,1 \
    torchrun --standalone --nproc_per_node=2 \
      python/triton_dist/test/ascend/gmm-alltoallv-udma.py
"""

import csv
import itertools
import json
import os
import sys
from pathlib import Path

import shmem as ash
import torch
import torch.distributed as dist
import torch_npu
from prof import (
    load_tutorial,
    perf_enabled,
    prof,
    prof_report,
    run_options,
    select_cases,
    verify_enabled,
)

tut = load_tutorial("gmm-alltoallv-udma")

CASE_CSV = Path(__file__).resolve().with_name("gmm-alltoallv-case.csv")
SEED = 20260811


def read_test_cases(path: Path) -> list[tuple[int, int, int]]:
    """Read the M, K, N shape table of this operator."""
    cases = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            cases.append((int(row["M"]), int(row["K"]), int(row["N"])))
    if not cases:
        raise ValueError(f"{path} has no cases")
    return cases


def weight_seed(case_index: int, owner_rank: int) -> int:
    """Seed of one rank's weights for one case; identical on every rank and pass."""
    return SEED + owner_rank * 1000003 + case_index * 10007


def is_out_of_memory(error: Exception) -> bool:
    """Return whether an allocation failure means the device ran out of memory."""
    text = str(error).lower()
    return "out of memory" in text


def case_fence(
    store,
    tag: str,
    rank: int,
    world_size: int,
    ok: bool,
) -> list[dict]:
    """Publish one rank's outcome for a case, then read every peer's.

    A rank that failed early must not skip this rendezvous: the store-based
    validation of the case waits on keys which only a participating rank writes.
    Carrying the outcome through the store instead of a collective keeps that
    rendezvous independent of the barrier the rounds themselves already use.
    """
    key_prefix = f"gmm_alltoallv_udma/{tag}"
    payload = {"ok": bool(ok)}
    store.set(f"{key_prefix}/{rank}", json.dumps(payload))
    return [json.loads(store.get(f"{key_prefix}/{peer}").decode("utf-8")) for peer in range(world_size)]


def main() -> int:
    run_options()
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

    experts_per_rank = int(os.environ.get("TRITON_EXPERTS_PER_RANK", "2"))
    sparse = tut._env_flag("TRITON_SPARSE", "1")
    route_modes = tuple(
        value.strip()
        for value in os.environ.get("TRITON_ROUTE_MODES", "random").split(",")
        if value.strip()
    )
    if len(route_modes) != 1:
        raise ValueError("TRITON_ROUTE_MODES must contain exactly one mode")
    route_mode = route_modes[0]
    cases = select_cases(read_test_cases(CASE_CSV))
    # The ACLSHMEM heap has to cover the largest *single* case, not the product of
    # the largest M and the largest N: those come from different rows, and their
    # product can exceed the device even when every case fits comfortably.
    heap_case = max(cases, key=lambda case: case[0] * case[2])
    heap_m, heap_n = heap_case[0], heap_case[2]

    def generate_weights(case_index: int, owner_rank: int, k: int, n: int) -> torch.Tensor:
        torch.manual_seed(weight_seed(case_index, owner_rank))
        return torch.randn((experts_per_rank, k, n), dtype=torch.float16).npu()

    def build_case(case_index: int, m: int, k: int, n: int) -> dict:
        """Build one case inside the UDMA phase, from its index alone.

        The weights, the route and the fp32 golden are all reproduced from
        ``case_index``, so this pass needs no HCCL collective while ACLSHMEM
        UDMA is live.
        """
        gmm_block_m, gmm_block_n, gmm_block_k = tut._effective_tiles(m, k, n)
        weights = generate_weights(case_index, rank, k, n)
        sample = tut.prepare_route(
            m, k, world_size, experts_per_rank, rank, case_index, route_mode, store, sparse
        )
        recv = tut.build_receive_buffer(
            sample.activations, sample.token_counts, rank, world_size, experts_per_rank
        )
        metadata = tut._build_oneshot_metadata(
            sample.token_counts, rank, world_size, experts_per_rank, gmm_block_m
        )
        ws_offsets, dst_offsets = tut._baseline_offsets(
            sample.token_counts, rank, world_size, experts_per_rank
        )
        baseline_plan = tut.build_baseline_plan(
            sample.token_counts, rank, world_size, experts_per_rank, ws_offsets, dst_offsets
        )
        # The fp32 golden and the all-rank weights it multiplies exist only for the
        # correctness check; --mode=perf must not pay their memory and time.
        expected = None
        if verify_enabled():
            full_weights = torch.cat(
                [generate_weights(case_index, owner, k, n) for owner in range(world_size)], dim=0
            )
            expected = tut.golden_fp32(
                sample.activations,
                full_weights,
                sample.token_counts,
                rank,
                world_size,
                experts_per_rank,
            )
            del full_weights
        return {
            "weights": weights,
            "recv": recv,
            "metadata": metadata,
            "baseline_plan": baseline_plan,
            "expected": expected,
            "gmm_block_m": gmm_block_m,
            "gmm_block_n": gmm_block_n,
            "gmm_block_k": gmm_block_k,
        }

    failures: list[str] = []
    skipped: list[str] = []

    def record_case_error(m: int, k: int, n: int, error: Exception) -> None:
        """Report one failed shape once, on the rank that hit it, and keep going.

        A shape can fail on some ranks and not on others, so the line carries the
        rank and is printed where the failure happened instead of being repeated
        by every rank at the end of the sweep.
        """
        case_id = f"m{m}_k{k}_n{n}"
        if isinstance(error, RuntimeError) and is_out_of_memory(error):
            skipped.append(f"{case_id}: {error}")
            print(f"SKIP (OOM) rank={rank} m={m} k={k} n={n}", flush=True)
            return
        failures.append(f"{case_id}: {type(error).__name__}: {error}")
        print(f"GMM_ALLTOALLV_FAILED rank={rank} m={m} k={k} n={n}: {error}", flush=True)

    if rank == 0:
        print(
            f"GMM_ALLTOALLV_CASES mode=udma cases={len(cases)} "
            f"route={route_mode} sparse={int(sparse)} "
            f"heap_case=m{heap_case[0]}_k{heap_case[1]}_n{heap_case[2]} "
            f"timing={'event_timing' if perf_enabled() else 'off'} "
            f"reference={'after_init' if perf_enabled() else 'off'}",
            flush=True,
        )
    if ash.set_conf_store_tls(False, "") != 0:
        raise RuntimeError("aclshmem set_conf_store_tls failed")
    attributes = ash.InitAttr()
    attributes.my_rank = rank
    attributes.n_ranks = world_size
    # One symmetric heap holds every sampled shape; each case allocates its own
    # output buffer inside it and frees it again.
    attributes.local_mem_size = tut.symmetric_memory_size(world_size, heap_m, heap_n)
    address = os.environ.get("ASH_MASTER_ADDR", "") or os.environ.get("MASTER_ADDR", "127.0.0.1")
    port = os.environ.get("ASH_MASTER_PORT", "28980")
    attributes.ip_port = f"tcp://{address}:{port}"
    attributes.option_attr.data_op_engine_type = ash.OpEngineType.UDMA
    if rank == 0:
        print(f"GMM_ALLTOALLV_LOCAL_MEM_SIZE_BYTES={attributes.local_mem_size}", flush=True)
    if ash.aclshmem_init(attributes) != 0:
        raise RuntimeError("aclshmem_init failed for UDMA")
    tut.host_barrier(store, "cases_oneshot_init", rank, world_size)

    # host_barrier keys persist in the TCPStore, so every round needs a fresh tag;
    # a reused key would let a fast rank read a stale "1" and pass early.
    barrier_round = itertools.count()

    def udma_barrier() -> None:
        tut.host_barrier(store, f"cases_round_{next(barrier_round)}", rank, world_size)

    # One pass inside the UDMA phase: reference, kernel, validation and the case
    # result line per shape.
    try:
        for case_index, (m, k, n) in enumerate(cases):
            output = None
            actual = None
            expected = None
            ok = True
            if rank == 0:
                print(f"[CASE] {case_index + 1}/{len(cases)} m={m} k={k} n={n}", flush=True)
            try:
                try:
                    case = build_case(case_index, m, k, n)
                    output = ash.aclshmem_create_tensor(
                        [world_size * m, n], dtype=torch.float16, device_id=local_rank
                    )
                    workspace = torch.empty((world_size * m, n), dtype=torch.float16).npu()
                    baseline_buffer = torch.zeros((world_size * m, n), dtype=torch.float16).npu()
                    tail_guard = tut.OutputTailGuard.create(world_size * m)
                    launchers = tut.RoundLaunchers(
                        oneshot=tut.KernelLauncher(tut._gmm_alltoallv_oneshot_kernel),
                    )

                    def invoke(
                        recv=case["recv"],
                        weights=case["weights"],
                        metadata=case["metadata"],
                        block_m=case["gmm_block_m"],
                        block_n=case["gmm_block_n"],
                        block_k=case["gmm_block_k"],
                        output=output,
                        workspace=workspace,
                        tail_guard=tail_guard,
                        launchers=launchers,
                    ):
                        tut.launch_gmm_alltoallv_udma(
                            recv,
                            weights,
                            workspace,
                            output,
                            rank,
                            world_size,
                            block_m,
                            block_n,
                            block_k,
                            metadata=metadata,
                            tail_guard=tail_guard,
                            launchers=launchers,
                        )
                        return output

                    @prof(label="gmm_alltoallv_udma", barrier=udma_barrier)
                    def run_kernel():
                        return invoke()

                    # The mixed part of this variant: the torch_npu reference is an
                    # HCCL operation (grouped matmul + result all-to-all) submitted
                    # while ACLSHMEM UDMA is live, with the default dist.barrier
                    # rounds.  Only the kernel rounds keep the TCPStore barrier.
                    @prof(label="torch_npu_reference")
                    def run_reference(
                        recv=case["recv"],
                        weights=case["weights"],
                        baseline_plan=case["baseline_plan"],
                        baseline_buffer=baseline_buffer,
                    ):
                        return tut.baseline_output(recv, weights, baseline_buffer, baseline_plan)

                    if perf_enabled():
                        run_reference()
                    actual = run_kernel()
                    expected = case["expected"]
                    if perf_enabled():
                        prof_report(run_reference, run_kernel, context=f"m{m}_k{k}_n{n}")
                    # The reference buffer is the largest tensor only one of the two
                    # measurements needs; release it before the next case allocates.
                    del case, run_reference, baseline_buffer
                except Exception as error:  # noqa: BLE001 - one shape must not stop the sweep
                    ok = False
                    record_case_error(m, k, n, error)

                # A rank that stopped early skipped its share of the collectives
                # inside build_case, so every rank reports its outcome here before
                # this case is validated: a rank without a result must not leave the
                # others waiting on the store keys they read next.
                payloads = case_fence(
                    store,
                    f"cases_status_{case_index}",
                    rank,
                    world_size,
                    ok,
                )
                if verify_enabled():
                    if all(payload["ok"] for payload in payloads):
                        try:
                            torch.npu.synchronize()
                            tut.validate_against_torch_npu(
                                store,
                                f"cases_validation_{case_index}",
                                actual,
                                expected,
                                rank,
                                world_size,
                                tut.precision_rtol(k),
                            )
                            if rank == 0:
                                print(f"[PASS] m{m} k{k} n{n}: output matches the fp32 golden", flush=True)
                        except Exception as error:  # noqa: BLE001 - one shape must not stop the sweep
                            record_case_error(m, k, n, error)
                    elif ok:
                        skipped.append(f"m{m}_k{k}_n{n}: validation skipped, another rank failed the case")

            finally:
                if output is not None:
                    ash.aclshmem_free_tensor(output)

        if rank == 0:
            print(
                f"GMM_ALLTOALLV_CASES_DONE mode=udma cases={len(cases)} "
                f"failed={len(failures)} skipped={len(skipped)}",
                flush=True,
            )
    finally:
        ash.aclshmem_finalize()
        if dist.is_initialized():
            dist.destroy_process_group()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
