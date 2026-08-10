# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# NPU test: two chained matmuls via make_matmul (linear under the hood for
# execution; OpGraph export uses Matmul + Ascend wire layout). Assert vs torch
# and check OpGraph bytes against the checked-in Ascend-aligned expected blob.
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_two_matmul
import argparse
import os
import tempfile

import torch
from triton_dist.mega_kernel_ascend import ModelBuilder
from triton_dist.mega_triton_kernel.core.op_graph import MemoryPool

_EXPECTED_OPGRAPH = os.path.join(os.path.dirname(__file__), "two_matmul_opgraph.expected.bin")
# Fixed External device address of `weight` in the Ascend reference OpGraph dump.
_WEIGHT_EXTERNAL_ADDR = 0x12C0C0013000


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default=False, action="store_true", help="enable profiling")
    parser.add_argument("--intra_kernel_profile", default=False, action="store_true",
                        help="enable intra kernel profiling")
    parser.add_argument("--enable_runtime_scheduler", default=False, action="store_true",
                        help="enable runtime scheduler")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    torch.npu.set_device(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(0)

    builder = ModelBuilder(enable_profiling=args.intra_kernel_profile,
                           enable_runtime_scheduler=args.enable_runtime_scheduler)
    M, K, N1, N2 = 128, 256, 128, 256
    dtype = torch.bfloat16

    # Out = (A @ B) @ weight
    a = torch.randn((M, K), dtype=dtype, device="npu") / 10
    b = torch.randn((K, N1), dtype=dtype, device="npu") / 10
    weight = torch.randn((N1, N2), dtype=dtype, device="npu") / 10
    mid = torch.zeros((M, N1), dtype=dtype, device="npu")
    out = torch.zeros((M, N2), dtype=dtype, device="npu")

    # Declaration order == Ascend wire tensor ids.
    builder.declare_tensor(a, "A", pool_hint=int(MemoryPool.Recyclable), external_addr=0)
    builder.declare_tensor(b, "B", pool_hint=int(MemoryPool.Persistent), external_addr=0)
    builder.declare_tensor(weight, "weight", pool_hint=int(MemoryPool.External),
                           external_addr=_WEIGHT_EXTERNAL_ADDR)
    builder.declare_tensor(mid, "Matmul0.out", pool_hint=int(MemoryPool.Recyclable),
                           external_addr=0)
    builder.declare_tensor(out, "Matmul1.out", pool_hint=int(MemoryPool.Recyclable),
                           external_addr=0)

    builder.make_matmul(a, b, mid, layer_id=0)
    builder.make_matmul(mid, weight, out, layer_id=1)

    with open(_EXPECTED_OPGRAPH, "rb") as f:
        expected = f.read()
    fd, actual_path = tempfile.mkstemp(suffix="_two_matmul_opgraph.bin")
    os.close(fd)
    try:
        builder.save_opgraph(actual_path)
        with open(actual_path, "rb") as f:
            actual = f.read()
    finally:
        os.remove(actual_path)
    assert actual == expected, (
        f"OpGraph bytes differ from {os.path.basename(_EXPECTED_OPGRAPH)}: "
        f"got {len(actual)} vs expected {len(expected)}")
    print(f"[OK] OpGraph matches {os.path.basename(_EXPECTED_OPGRAPH)} "
          f"via save_opgraph ({len(actual)} bytes)")

    builder.compile()

    def alloc_fn(size, alignment, stream):
        return torch.empty(size, device="npu", dtype=torch.int8)
    import triton
    triton.set_allocator(alloc_fn)

    for i in range(30):
        tmp_a = torch.randn(a.shape, dtype=dtype, device="npu") / 10
        a.copy_(tmp_a)
        builder.run()

        mid_ref = torch.matmul(a, b)
        out_ref = torch.matmul(mid_ref, weight)
        torch.testing.assert_close(mid_ref, mid, atol=0, rtol=0)
        torch.testing.assert_close(out_ref, out, atol=0, rtol=0)

    print("[OK] test_two_matmul passed: mega-kernel (A@B)@weight matches "
          f"torch on NPU ({builder.device_prop.NUM_SMS} SMs, 30 iters).")
    builder.finalize()
