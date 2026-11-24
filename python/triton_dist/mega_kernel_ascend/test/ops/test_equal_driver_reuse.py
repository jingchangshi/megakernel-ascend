# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""NPU regression: switch equal kernels and graphs in ONE Python process."""

import hashlib
from pathlib import Path

import torch
import torch_npu  # noqa: F401 -- register the NPU backend

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade import driver
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingOptions


SENTINEL = -7
HIGH_WORD_VALUES = [3, 2**40 + 3, -(2**40) + 3, -(2**63), 2**63 - 1]


def check_result(label, expected, output):
    actual = output.cpu()
    unwritten = (actual == SENTINEL).nonzero(as_tuple=True)[0]
    bad = (actual != expected).nonzero(as_tuple=True)[0]
    print(
        f"[CHECK] {label}: mismatches={bad.numel()}/{actual.numel()}, "
        f"unwritten={unwritten.numel()}",
        flush=True,
    )
    if bad.numel():
        print("bad indices[:64]:", bad[:64].tolist(), flush=True)
        print("expected[:64]:", expected[:64].tolist(), flush=True)
        print("actual[:64]:", actual[:64].tolist(), flush=True)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def run_case(label, values, dtype, scalar, *, auto=False, repeat=False):
    host = torch.tensor(values, dtype=dtype)
    expected = (host == scalar).to(torch.int8)
    x = host.to("npu:0")
    output = torch.full(host.shape, SENTINEL, dtype=torch.int8, device="npu:0")
    kwargs = {"hardware": HardwareProfile.pinned("950")}
    if auto:
        kwargs["tiling_options"] = TilingOptions(prune=True)
    builder = ModelBuilder(**kwargs)
    builder.make_equal_scalar_1d(x, output, scalar_value=scalar)
    compile_exported(builder)
    resolved = builder.tiling_table()[0]
    print(
        f"[CASE] {label}: dtype={dtype}, N={host.numel()}, scalar={scalar}, "
        f"tiles={resolved.tilecnt}, geometry={resolved.tile_geometry}",
        flush=True,
    )
    try:
        # The megakernel driver uses its own stream. Finish input preparation
        # and sentinel writes on the PyTorch stream before handing it pointers.
        torch.npu.synchronize()
        builder.run(device_id=0)
        check_result(label, expected, output)
        if repeat:
            prepared = builder.runtime_report()
            builder._freeze_runtime()
            x.copy_(host.flip(0).to(x.device))
            expected = (host.flip(0) == scalar).to(torch.int8)
            output.fill_(SENTINEL)
            torch.npu.synchronize()
            builder.run(device_id=0)
            check_result(label + " / same builder again", expected, output)
            replayed = builder.runtime_report()
            for key in ("graph_id", "aic_context", "context_uploads", "callback_uploads"):
                assert replayed[key] == prepared[key], (key, prepared[key], replayed[key])
    finally:
        builder.finalize()


def main():
    torch.npu.set_device(0)
    path = Path(driver.__file__).with_suffix(".cpp")
    print("[DRIVER]", path, flush=True)
    print("[DRIVER SHA256]", hashlib.sha256(path.read_bytes()).hexdigest(), flush=True)
    # Begin with the original 16-tile I32 case, then expose unexecuted tails
    # with sentinel bytes and dense matches instead of initially-zero output.
    run_case("I32 first / 16 tiles", list(range(16)), torch.int32, 3)
    run_case("I32 / 28 tiles", [3, 7] * 28, torch.int32, 3)
    run_case("I32 / 24 tiles", [-3, 2] * 24, torch.int32, -3)
    for scalar in HIGH_WORD_VALUES:
        run_case(
            f"I64 high words / scalar={scalar}",
            HIGH_WORD_VALUES * 155, torch.int64, scalar,
        )
    run_case("back to I32 / dense mask", [3, 1, 3, -2, 3] * 155, torch.int32, 3)
    run_case("I64 again / short graph", [3, 2**40 + 3] * 8, torch.int64, 3)
    run_case("back to I32 / 24 tiles", [3, -3] * 24, torch.int32, -3, repeat=True)
    run_case("I32 auto-tiling", [3 if i % 3 == 0 else -1 for i in range(769)],
             torch.int32, 3, auto=True)
    print("[PASS] all 12 cases + repeated builder passed in ONE process", flush=True)


if __name__ == "__main__":
    main()
