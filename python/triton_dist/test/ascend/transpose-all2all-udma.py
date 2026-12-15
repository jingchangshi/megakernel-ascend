# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

r"""Verify and benchmark the UDMA transpose all-to-all tutorial kernel.

Use --mode=verify to compare outputs with the golden reference, --mode=perf
to time both implementations, or --mode=both (default) to do both.
Set QP_NUM (default 2) alongside QP_SET_NET_LAYER, QP_NET_LAYERS,
INTRA_NODE_QP_NUM, INTER_NODE_QP_NUM, INTER_FRAME_QP_NUM and NODES_PER_FRAME.
A2A_BENCH_S and A2A_BENCH_H override the default sweep of 360 shapes. For example:

    ASCEND_RT_VISIBLE_DEVICES=0,1 \
    torchrun --standalone --nproc_per_node=2 \
      python/triton_dist/test/ascend/transpose-all2all-udma.py --mode=verify --case=random
"""

import os

import shmem as ash
import torch
import torch.distributed as dist
from triton.runtime import driver

from prof import check_all_ranks_close, load_tutorial, prof, prof_report, run_options, select_cases
from utils import init_aclshmem

tut = load_tutorial("transpose-all2all-udma")


def select_comm_block_rows(heads_per_rank: int, sequence_length: int) -> int:
    """Select UDMA GET communication block rows by (H, S) for pack/GET overlap."""
    if sequence_length <= 4096:
        return tut.DEFAULT_BLOCK_ROWS
    if heads_per_rank == 1:
        return 2048 if sequence_length <= 8192 else 4096
    if heads_per_rank == 2:
        return 2048
    if heads_per_rank <= 8:
        return 1024
    return tut.DEFAULT_BLOCK_ROWS


def select_intra_qp_num(ranks_per_node: int, s: int, h: int, qp_num: int) -> int:
    """Select default intra-node active QP count per peer for (ranks_per_node, S, H)."""
    if os.environ.get("QP_SET_NET_LAYER", "0").strip() == "1":
        return qp_num
    if ranks_per_node <= 4:
        return qp_num
    if ranks_per_node == 8:
        return min(2, qp_num) if (s <= 4096 and h <= 3) else 1
    return 1


def main():
    pe = dist.get_rank()
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = dist.get_world_size()
    bench_s, bench_h = tut.bench_shapes()
    cases = select_cases([(s, h) for s in bench_s for h in bench_h])
    pool_bytes = tut.ash_pool_bytes(
        world_size, bench_s, bench_h, block_rows_fn=select_comm_block_rows
    )

    qp_num, layer_mode = tut.set_udma_qp_num()
    vec_num = driver.active.utils.get_aivector_core_num()
    cfg = tut._resolve_udma_config(world_size, vec_num)
    if pe == 0:
        print(
            f"op=transpose-all2all-udma ranks={world_size} "
            f"qp_num={qp_num} "
            f"tier_qp_num=intra:{cfg['INTRA_QP_NUM']}"
            f"/node:{cfg['INTER_NODE_QP_NUM']}"
            f"/frame:{cfg['INTER_FRAME_QP_NUM']} "
            f"net_layer={layer_mode} "
            f"aicore_num={driver.active.utils.get_aicore_num()} "
            f"vector_cores={vec_num} "
            f"buffer_num={tut.BUFFER_NUM} "
            f"cases={len(cases)}",
            flush=True,
        )
    dist.barrier()
    init_aclshmem(pe, world_size, pool_bytes, ash.OpEngineType.UDMA)
    try:
        for case_idx, (S, H) in enumerate(cases):
            dist.barrier()

            dtype = torch.bfloat16
            n_head = H * world_size
            D = tut.COMM_BLOCK_D

            C_local = torch.empty((world_size * S, H, D), dtype=dtype).npu()
            tile_size = select_comm_block_rows(H, S)
            intra_qp_default = select_intra_qp_num(
                cfg["RANKS_PER_NODE"], S, H, qp_num
            )
            staging_elements, signal_elements = tut.workspace_sizes(
                S, H, world_size, comm_block_s=tile_size
            )
            staging = ash.aclshmem_create_tensor(
                [staging_elements], dtype=dtype, device_id=local_rank
            )
            ready = ash.aclshmem_create_tensor(
                [signal_elements], dtype=torch.int64, device_id=local_rank
            )
            torch.npu.synchronize()
            dist.barrier()
            try:
                packed = torch.empty((world_size, S, H, D), dtype=dtype).npu()
                recv = torch.empty_like(C_local)

                # Create input tensor with seeded data
                torch.manual_seed(42 + case_idx * world_size + pe)
                A_local = torch.randn([S, n_head, D], dtype=dtype).npu()

                @prof(label="transpose_all2all_udma")
                def run_golden():
                    return tut.torch_transpose_a2a(
                        A_local, world_size, packed=packed, recv=recv
                    )

                # prof completes/synchronizes all ranks before the next reset;
                # its prepare hook and barrier keep resets outside event timing.
                @prof(label="transpose_all2all_udma", prepare=lambda: ready.zero_())
                def run_kernel():
                    return tut.hccl_transpose_a2a_kernel_launcher(
                        A_local,
                        C_local,
                        staging,
                        pe,
                        world_size,
                        ready,
                        comm_block_s=tile_size,
                        intra_qp_num=intra_qp_default,
                    )

                C_golden = run_golden()
                launch_ai_cores = run_kernel()
                active_intra_qp = (
                    int(tut.INTRA_NODE_QP_NUM)
                    if tut.INTRA_NODE_QP_NUM is not None
                    else intra_qp_default
                )
                eff_qp = (
                    active_intra_qp
                    if world_size == cfg["RANKS_PER_NODE"]
                    else qp_num
                )
                prof_report(
                    run_golden,
                    run_kernel,
                    context=f"S={S} H={H} cores={launch_ai_cores} qp_num={eff_qp} tile_size={tile_size}",
                )
                check_all_ranks_close(
                    C_local, C_golden, rtol=5e-3, atol=5e-3, context=f"S={S}, H={H}"
                )

                del C_golden, recv, packed, A_local, C_local

            finally:
                ash.aclshmem_free_tensor(staging)
                ash.aclshmem_free_tensor(ready)
                dist.barrier()
    finally:
        ash.aclshmem_finalize()
        dist.destroy_process_group()


if __name__ == "__main__":
    run_options()
    torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend="hccl")
    main()
