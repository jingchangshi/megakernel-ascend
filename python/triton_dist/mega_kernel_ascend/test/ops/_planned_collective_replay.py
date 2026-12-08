# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Device regression shared by the existing distributed collective entries."""
import time

from triton_dist.mega_kernel_ascend.models_blade.memory import SHMEM_PREFIX_BYTES
from triton_dist.mega_kernel_ascend.models_blade.shmem import ShmemHeap


def check_planned_replay(torch, dist, ash, ModelBuilder, rank, world_size, kind):
    shape = (7, 147)  # row, reduction and byte-copy tails
    heap_tensor = ash.aclshmem_create_tensor(
        [SHMEM_PREFIX_BYTES + 100 * 1024 * 1024 + 2176],
        dtype=torch.uint8, device_id=rank)
    heap = ShmemHeap(heap_tensor, rank=rank, world_size=world_size)
    builders = []
    cases = []
    try:
        heap.initialize()
        x = torch.empty(shape, dtype=torch.bfloat16, device=f"npu:{rank}")
        other = torch.empty_like(x)
        zero = torch.zeros_like(x)
        output_shape = shape if kind == "reduce" else (shape[0], shape[1] * world_size)
        for native in (True, False):
            builder = ModelBuilder(rank=rank, world_size=world_size, memory_policy="planned",
                                   intended_block_dim=max(8, world_size), enable_static_fusion=True)
            builders.append(builder)
            builder.bind_shmem(heap)
            outputs = [torch.empty(output_shape, dtype=x.dtype, device=x.device) for _ in range(2)]
            for source, output in zip((x, other), outputs):
                staged = builder.intermediate(f"local_{len(builder._op_table)}", like=source)
                builder.make_add(source, zero, staged)
                source = staged
                if kind == "reduce":
                    if native:
                        builder.make_ascendc_all_reduce(source, output)
                    else:
                        builder.make_allreduce(source, output, block_size=8192)
                elif native:
                    builder.make_ascendc_all_gather(source, output)
                else:
                    builder.make_all_gather(source, output)
            builder.compile()
            report = builder.prepare(device_id=rank)
            flags = [row for row in report["tensors"] if row["pool"] == 4]
            expected_flags = [] if native and kind == "gather" else [(0, 1024), (1024, 1024)]
            assert [(row["offset"], row["bytes"]) for row in flags] == expected_flags
            assert report["pools"]["ShmemPersistent"] == SHMEM_PREFIX_BYTES
            cases.append((builder, outputs))
        for step in range(2):
            value = step
            x.fill_(rank + 1 + value)
            other.fill_(rank + 11 + value)
            if rank == world_size - 1 and step == 0:
                time.sleep(0.02)
            # Same flags/stage, different binaries and tile counts. No host
            # barrier between collectives, graph switches or replays.
            snapshots = []
            for index in (0, 1, 0):
                builder, outputs = cases[index]
                builder.run(device_id=rank)
                for extra, output in zip((0, 10), outputs):
                    if kind == "reduce":
                        expected = world_size * (world_size + 1) // 2 + world_size * (value + extra)
                        expected = torch.full_like(output, expected)
                    else:
                        expected = torch.cat([torch.full_like(x, peer + 1 + value + extra)
                                              for peer in range(world_size)], dim=1)
                    snapshots.append((output.clone(), expected))
                builder.record_consumer()
            for actual, expected in snapshots:
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    finally:
        for builder in builders:
            builder.finalize()
        torch.npu.synchronize()
        dist.barrier()
        heap = None
        ash.aclshmem_free_tensor(heap_tensor)
