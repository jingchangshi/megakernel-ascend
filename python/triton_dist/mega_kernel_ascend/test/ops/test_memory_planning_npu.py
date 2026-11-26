# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_memory_planning_npu
# CONDITION: ASCEND
"""Single-device A5 regression for memory reuse, replay, initialization and rebinding."""
if __name__ == "__main__":
    if __package__:
        from ._memory_test_runner import run_with_timeout
    else:
        from _memory_test_runner import run_with_timeout
    run_with_timeout(__file__, 1800)

import argparse
import os


def check_reuse_and_replay(torch, ModelBuilder, device):
    x = torch.full((256,), -2, device=device, dtype=torch.bfloat16)
    rhs = torch.ones_like(x)
    cases = []
    try:
        for reuse, branch in ((False, False), (True, False), (True, True)):
            b = ModelBuilder(memory_policy="planned", intended_block_dim=4)
            out = torch.empty_like(x)
            cases.append((b, out, branch))
            h = [b.intermediate(f"h{i}", like=x) for i in range(4)]
            for lhs, other, result in ((x, rhs, h[0]), (h[0], rhs, h[1]), (h[1], rhs, h[2]),
                                       (h[2], h[0] if branch else rhs, h[3]),
                                       (h[3], h[1] if branch else rhs, out)):
                b.make_add_1d(lhs, other, result, TILE_N=256)
            b.compile()
            report = b.prepare(device_id=device.index, reuse=reuse)
            capacity = x.numel() * x.element_size()
            assert report["baseline_bytes"] == 4 * capacity
            assert report["saved_bytes"] == (capacity if reuse and not branch else 0)
        addresses = [b.device_ptr("h0") for b, _, _ in cases]
        caller = torch.npu.Stream(device=device)
        caller.wait_stream(torch.npu.current_stream(device))
        for step in range(3):
            with torch.npu.stream(caller):
                x.fill_(step - 2)
                for index in (0, 1, 2, 1):
                    b, out, branch = cases[index]
                    b.run(device_id=device.index)
                    first, second = x + rhs, (x + rhs) + rhs
                    expected = ((second + rhs) + (first if branch else rhs)) + (second if branch else rhs)
                    torch.testing.assert_close(out, expected, atol=0, rtol=0)
                    b.record_consumer()
                    assert b.device_ptr("h0") == addresses[index]
        torch.npu.current_stream(device).wait_stream(caller)
    finally:
        for b, _, _ in cases:
            b.finalize()


def check_initialization_copy_and_rebind(torch, ModelBuilder, device):
    from triton_dist.mega_triton_kernel.core.op_graph import MemoryPool

    payload = lambda t: bytes(t.cpu().contiguous().view(torch.uint8).tolist())
    rhs = torch.ones(256, device=device, dtype=torch.bfloat16)
    initial = torch.full_like(rhs, 3)
    b = ModelBuilder(memory_policy="planned", intended_block_dim=4)
    try:
        x = b.managed_input("input", like=rhs, pool_hint=MemoryPool.Persistent, init_data=payload(initial))
        empty = torch.empty((0, 6144), device=device, dtype=torch.bfloat16)
        b.declare_tensor(empty, "empty", pool_hint=MemoryPool.External, external_addr=empty.data_ptr())
        b.declare_tensor(rhs, "rhs", pool_hint=MemoryPool.External, external_addr=rhs.data_ptr())
        hidden = b.intermediate("hidden", like=rhs)
        out = torch.empty_like(rhs)
        b.declare_tensor(out, "output", pool_hint=MemoryPool.External, external_addr=out.data_ptr())
        b.make_add_1d(x, rhs, hidden, TILE_N=256)
        b.make_add_1d(hidden, rhs, out, TILE_N=256)
        b.compile()
        b.prepare(device_id=device.index)
        assert b.copy_from("input") == payload(initial)
        assert b.device_ptr("empty") == empty.data_ptr()
        b.run(device_id=device.index, synchronize=True)
        torch.testing.assert_close(out, initial + rhs + rhs, atol=0, rtol=0)
        replacement = torch.full_like(rhs, 2)
        empty_replacement = torch.empty_like(empty)
        b.rebind_external({"rhs": replacement, "empty": empty_replacement})
        assert b.device_ptr("rhs") == replacement.data_ptr()
        assert b.device_ptr("empty") == empty_replacement.data_ptr()
        values = torch.full_like(rhs, 4)
        b.copy_to("input", payload(values))
        b.run(device_id=device.index, synchronize=True)
        torch.testing.assert_close(out, values + replacement + replacement, atol=0, rtol=0)
        assert b.copy_from("output") == payload(out)
        for current in (rhs, replacement, rhs):
            b.update_external_addrs(((rhs, current), (empty, empty_replacement)))
            assert b.device_ptr("rhs") == current.data_ptr()
            b.run(device_id=device.index, synchronize=True)
            torch.testing.assert_close(out, values + current + current, atol=0, rtol=0)
    finally:
        b.finalize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=int(os.environ.get("LOCAL_RANK", "0")))
    args = parser.parse_args()
    import torch
    import torch_npu  # noqa: F401
    from triton_dist.mega_kernel_ascend import ModelBuilder

    os.environ["TRITON_MEGAKERNEL"] = "1"
    if not torch.npu.is_available():
        raise RuntimeError("planned memory regression requires a real A5 NPU")
    torch.npu.set_device(args.device)
    device = torch.device("npu", args.device)
    check_reuse_and_replay(torch, ModelBuilder, device)
    check_initialization_copy_and_rebind(torch, ModelBuilder, device)
    print("PASS: memory reuse, replay, initialization, copy and rebinding")


if __name__ == "__main__":
    main()
