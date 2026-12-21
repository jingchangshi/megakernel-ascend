# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Compare the fused TD allreduce and AscendC one-shot allreduce on identical data.

Run this file with --help for options. Requires the Blade build environment,
SHMEM and at least two NPUs. Timings include the Blade launch/scheduler, not
just the operator body; host barriers and the HCCL correctness check are
outside the event interval.

Example:
  ASCEND_RT_VISIBLE_DEVICES=0,1 TRITON_MEGAKERNEL=1 \
  MEGA_KERNEL_HOME=../megakernel/output \
  python -m triton_dist.mega_kernel_ascend.test.ops.bench_allreduce_blade \
    --tokens 1 --hidden 6144 --backend both --warmup 10 --iters 50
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
    parser.add_argument("--tokens", type=positive_int, default=1)
    parser.add_argument("--hidden", type=positive_int, default=6144)
    parser.add_argument("--world-size", type=positive_int, default=2)
    parser.add_argument("--dtype", choices=("bfloat16",), default="bfloat16")
    parser.add_argument("--backend", choices=("both", "td", "ascendc"), default="both")
    parser.add_argument("--warmup", type=positive_int, default=10)
    parser.add_argument("--iters", type=positive_int, default=50)
    parser.add_argument("--block-dim", type=positive_int, default=24)
    parser.add_argument(
        "--tile-counts",
        type=positive_int,
        nargs="+",
        default=(1, 2, 4, 8),
        help="TD tile counts to sweep (each must be <= --block-dim)",
    )
    args = parser.parse_args(argv)
    if args.world_size < 2:
        parser.error("this comparison requires at least two ranks")
    if args.backend != "td" and args.world_size > args.block_dim:
        parser.error("AscendC needs at least one resident tile per rank")
    return args


def _align256(value):
    return max(8192, (int(value) + 8191) // 8192 * 8192)


def td_block_sizes(args):
    n = args.tokens * args.hidden
    sizes = []
    for tiles in args.tile_counts:
        if tiles > args.block_dim:
            continue
        block = _align256((n + tiles - 1) // tiles)
        tilecnt = (n + block - 1) // block
        if tilecnt <= args.block_dim and block not in sizes:
            sizes.append(block)
    return sizes


def _log(rank, msg):
    print(f"[bench rank {rank}] {msg}", flush=True)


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
        f"{os.environ.get('ASH_MASTER_PORT', '8672')}"
    )
    attr.option_attr.data_op_engine_type = ash.OpEngineType.UDMA
    if ash.aclshmem_init(attr) != 0:
        raise RuntimeError("aclshmem_init failed")
    _log(rank, f"shmem init ok n_ranks={world_size} "
               f"visible={os.environ.get('ASCEND_RT_VISIBLE_DEVICES')} "
               f"npu_count={torch.npu.device_count()}")

    device, dtype = f"npu:{rank}", getattr(torch, args.dtype)
    elem = torch.tensor([], dtype=dtype).element_size()
    n = args.tokens * args.hidden
    # Small integers per rank: sums stay exactly representable in bf16, so
    # the HCCL reference and the kernel must agree bitwise regardless of the
    # reduction order. Data content does not affect timing.
    base = torch.full((args.tokens, args.hidden), float(rank + 1),
                      dtype=dtype, device=device)
    x, y = base.clone(), torch.empty_like(base)

    variants = []
    if args.backend in ("both", "td"):
        variants.extend(("td", block) for block in td_block_sizes(args))
    if args.backend in ("both", "ascendc"):
        variants.append(("ascendc", None))

    _log(rank, f"variants={[(b, blk) for b, blk in variants]}")
    for backend, block in variants:
        _log(rank, f"variant start backend={backend} block={block}")
        buffers = []
        builder = ModelBuilder(
            rank=rank,
            world_size=world_size,
            intended_block_dim=args.block_dim,
            tiling_options=TilingOptions(prune=False),
        )
        if backend == "td":
            tilecnt = (n + block - 1) // block
            sync_tilecnt = max(tilecnt, world_size)
            stage = ash.aclshmem_create_tensor(
                [n], dtype=dtype, device_id=rank)
            sync = ash.aclshmem_create_tensor(
                [(world_size + sync_tilecnt * (world_size + 1)) * 16], dtype=torch.int32, device_id=rank)
            buffers.extend((stage, sync))
            sync.zero_()
            builder.make_allreduce(x, y, stage, sync, block_size=block)
        else:
            stage = ash.aclshmem_create_tensor(
                list(x.shape), dtype=dtype, device_id=rank)
            sync = ash.aclshmem_create_tensor([256], dtype=torch.int32, device_id=rank)
            buffers.extend((stage, sync))
            sync.zero_()
            builder.make_ascendc_all_reduce(x, y, stage, sync)
        torch.npu.synchronize()
        dist.barrier()
        _log(rank, "built; compiling")
        if backend == "td":
            compile_exported(builder)
        else:
            builder.compile()
        dist.barrier()
        _log(rank, "compiled; timing")

        samples = []
        stream = torch.npu.current_stream(rank)
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        for iteration in range(args.warmup + args.iters):
            # New data each round catches stale stage/flags across generations.
            x.copy_(base + iteration % 7)
            y.fill_(float("nan"))
            torch.npu.synchronize()
            dist.barrier()
            mark = iteration == 0 or iteration == args.warmup + args.iters - 1
            if mark:
                _log(rank, f"iter {iteration}: before run")
            start.record(stream)
            builder.run(device_id=rank, stream=stream)
            end.record(stream)
            end.synchronize()
            elapsed_us = start.elapsed_time(end) * 1000
            if mark:
                _log(rank, f"iter {iteration}: after run {elapsed_us:.1f}us")
            dist.barrier()
            if mark:
                _log(rank, f"iter {iteration}: after barrier")
            ref = x.clone()
            dist.all_reduce(ref)
            max_abs = float((y.float() - ref.float()).abs().max().item())
            bad = torch.tensor([1 if max_abs > 3e-2 else 0],
                               dtype=torch.int32, device=device)
            dist.all_reduce(bad, op=dist.ReduceOp.MAX)
            if bad.item():
                if rank == 0:
                    print(f"[bench] MISMATCH backend={backend} "
                          f"block={block} iter={iteration} "
                          f"max_abs={max_abs:.6g}", flush=True)
                raise AssertionError(
                    f"{backend} block={block} iteration={iteration}: "
                    f"max_abs={max_abs:.6g}")
            if iteration >= args.warmup:
                samples.append(elapsed_us)

        _log(rank, f"timing loop done {backend} block={block}")
        timings = torch.tensor(samples, dtype=torch.float32, device=device)
        dist.all_reduce(timings, op=dist.ReduceOp.MAX)
        samples = timings.cpu().tolist()
        resolved = list(builder.tiling_table().values())[0]
        # Ring-equivalent algorithm bytes; both ops must move at least this.
        algo_bytes = 2.0 * (world_size - 1) / world_size * n * elem
        if rank == 0:
            median_us = statistics.median(samples)
            order = sorted(samples)
            p95 = order[min(len(order) - 1, int(0.95 * len(order)))]
            print(json.dumps(dict(
                backend=backend,
                tokens=args.tokens,
                hidden=args.hidden,
                n=n,
                dtype=args.dtype,
                world_size=world_size,
                block_dim=args.block_dim,
                td_block=block,
                tilecnt=resolved.tilecnt,
                iters=args.iters,
                timing_scope="Blade launch, slowest rank per iteration",
                median_us=median_us,
                min_us=min(samples),
                p95_us=p95,
                max_us=max(samples),
                algo_GBps=algo_bytes / (median_us * 1e-6) / 1e9,
                payload_GBps=(n * elem) / (median_us * 1e-6) / 1e9,
            )), flush=True)
        _log(rank, f"builder.finalize start {backend} block={block}")
        builder.finalize()
        _log(rank, f"builder.finalize done {backend} block={block}")
        torch.npu.synchronize()
        dist.barrier()
        for buf in reversed(buffers):
            ash.aclshmem_free_tensor(buf)

    _log(rank, "all variants done; before aclshmem_finalize")
    dist.barrier()
    ash.aclshmem_finalize()
    _log(rank, "aclshmem_finalize done")


def main():
    args = parse_args()
    from triton_dist.test.ascend.api.conftest import run_dist_test

    run_dist_test(_worker, world_size=args.world_size, args=(args,))


if __name__ == "__main__":
    main()
