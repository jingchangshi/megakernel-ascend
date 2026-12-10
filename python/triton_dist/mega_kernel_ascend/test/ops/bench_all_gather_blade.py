# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Compare column-concat Blade TD and AscendC on identical inputs.

Run this file with --help for options. Requires the Blade build environment,
SHMEM, and multiple NPUs. AscendC additionally requires its vendor operator.
Timings include the Blade launch/scheduler, not just the operator body.
Host barriers and correctness checks are outside the event interval.
"""

import argparse
import json
import os
import statistics


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=positive_int, default=128)
    parser.add_argument("--n", type=positive_int, default=256)
    parser.add_argument("--world-size", type=positive_int, default=2)
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--backend", choices=("both", "td", "ascendc"), default="both")
    parser.add_argument("--warmup", type=positive_int, default=5)
    parser.add_argument("--iters", type=positive_int, default=50)
    parser.add_argument("--block-dim", type=positive_int, default=8)
    parser.add_argument(
        "--copy-block",
        choices=("32x256", "16x512", "8x1024", "4x2048", "2x4096"),
        default="32x256",
        help="TD copy block; wider blocks are experimental",
    )
    parser.add_argument(
        "--tile-rows",
        type=positive_int,
        nargs="+",
        help="TD row windows; default sweeps up to eight tiles",
    )
    args = parser.parse_args(argv)
    if args.world_size < 2:
        parser.error("this comparison requires at least two ranks")
    if args.backend != "td" and args.world_size > args.block_dim:
        parser.error("AscendC needs at least one resident tile per rank")
    # The vendor stages one local shard before flags at 99 MiB.
    if args.backend != "td" and args.m * args.n * 2 > 99 * 1024**2:
        parser.error("local shard must fit before the vendor flag area")
    if args.tile_rows and any(
        (args.m + rows - 1) // rows > args.block_dim for rows in args.tile_rows
    ):
        parser.error("TD tile count must not exceed --block-dim")
    return args


def row_windows(args):
    if args.tile_rows:
        return list(dict.fromkeys(args.tile_rows))
    return list(
        dict.fromkeys(
            (args.m + tiles - 1) // tiles
            for tiles in (1, 2, 4, 8)
            if tiles <= args.block_dim
        )
    )


def _worker(rank, world_size, args):
    import torch
    import torch.distributed as dist
    import shmem as ash
    from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
    from triton_dist.mega_kernel_ascend.models_blade.tiling import TilingOptions
    from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported

    os.environ["TRITON_MEGAKERNEL"] = "1"
    if ash.set_conf_store_tls(False, "") != 0:
        raise RuntimeError("set_conf_store_tls failed")
    attr = ash.InitAttr()
    attr.my_rank, attr.n_ranks = rank, world_size
    attr.local_mem_size = 1024**3
    attr.ip_port = (
        f"tcp://{os.environ.get('ASH_MASTER_ADDR', '127.0.0.1')}:"
        f"{os.environ.get('ASH_MASTER_PORT', '8671')}"
    )
    attr.option_attr.data_op_engine_type = ash.OpEngineType.MTE
    if ash.aclshmem_init(attr) != 0:
        raise RuntimeError("aclshmem_init failed")

    device, dtype = f"npu:{rank}", getattr(torch, args.dtype)
    torch.manual_seed(42 + rank)
    base = torch.randn(args.m, args.n, dtype=dtype, device=device)
    local, output = base.clone(), torch.empty(
        (args.m, args.n * world_size), dtype=dtype, device=device
    )
    refs = [torch.empty_like(local) for _ in range(world_size)]
    variants = []
    if args.backend in ("both", "td"):
        variants.extend(("td", rows) for rows in row_windows(args))
    if args.backend in ("both", "ascendc"):
        variants.append(("ascendc", None))

    for backend, rows in variants:
        buffers = []
        builder = ModelBuilder(
            rank=rank,
            world_size=world_size,
            intended_block_dim=args.block_dim,
            tiling_options=TilingOptions(prune=False),
        )
        if backend == "td":
            tilecnt = (args.m + rows - 1) // rows
            stage = ash.aclshmem_create_tensor(
                [world_size * args.m * args.n], dtype=dtype, device_id=rank
            )
            sync = ash.aclshmem_create_tensor(
                [(2 * world_size + 1) * tilecnt * 16], dtype=torch.int32, device_id=rank
            )
            buffers.extend((stage, sync))
            sync.zero_()
            block_m, block_n = map(int, args.copy_block.split("x"))
            builder.make_all_gather(
                local,
                output,
                stage,
                sync,
                TILE_ROWS=rows,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
            )
        else:
            stage = ash.aclshmem_create_tensor(
                [100 * 1024**2], dtype=torch.uint8, device_id=rank
            )
            buffers.append(stage)
            stage[99 * 1024**2 :].zero_()
            builder.make_ascendc_all_gather(local, output, stage)
        torch.npu.synchronize()
        dist.barrier()
        if backend == "td":
            compile_exported(builder)
        else:
            builder.compile()
        dist.barrier()

        samples = []
        stream = torch.npu.current_stream(rank)
        start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(
            enable_timing=True
        )
        for iteration in range(args.warmup + args.iters):
            # Changing data catches stale stage data/flags across generations.
            local.copy_(base + iteration % 7)
            output.fill_(float("nan"))
            torch.npu.synchronize()
            dist.barrier()
            start.record(stream)
            builder.run(device_id=rank, stream=stream)
            end.record(stream)
            end.synchronize()
            elapsed_us = start.elapsed_time(end) * 1000
            # Required: no next-round push until all ranks stop reading stage.
            dist.barrier()
            dist.all_gather(refs, local)
            correct = torch.equal(output.cpu(), torch.cat(refs, dim=1).cpu())
            passed = torch.tensor([int(correct)], dtype=torch.int32, device=device)
            dist.all_reduce(passed, op=dist.ReduceOp.MIN)
            if not passed.item():
                raise AssertionError(
                    f"{backend} rows={rows} iteration={iteration}: mismatch"
                )
            if iteration >= args.warmup:
                samples.append(elapsed_us)

        timings = torch.tensor(samples, dtype=torch.float32, device=device)
        dist.all_reduce(timings, op=dist.ReduceOp.MAX)
        samples = timings.cpu().tolist()
        resolved = builder.tiling_table()[0]
        if rank == 0:
            print(
                json.dumps(
                    dict(
                        backend=backend,
                        m=args.m,
                        n=args.n,
                        dtype=args.dtype,
                        world_size=world_size,
                        block_dim=args.block_dim,
                        tile_rows=rows,
                        copy_block=args.copy_block if backend == "td" else None,
                        tilecnt=resolved.tilecnt,
                        iters=args.iters,
                        timing_scope="Blade launch, slowest rank per iteration",
                        median_us=statistics.median(samples),
                        min_us=min(samples),
                        max_us=max(samples),
                    )
                ),
                flush=True,
            )
        builder.finalize()
        torch.npu.synchronize()
        dist.barrier()
        for buf in reversed(buffers):
            ash.aclshmem_free_tensor(buf)
    dist.barrier()
    ash.aclshmem_finalize()


def main():
    args = parse_args()
    from triton_dist.test.ascend.api.conftest import run_dist_test

    run_dist_test(_worker, world_size=args.world_size, args=(args,))


if __name__ == "__main__":
    main()
