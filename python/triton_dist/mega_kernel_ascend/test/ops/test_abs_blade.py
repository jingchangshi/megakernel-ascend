# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_abs_blade
# CONDITION: ASCEND

import os
import torch
from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)
    rows, cols = 53, 257
    values = torch.arange(
        rows * cols, dtype=torch.int32, device="npu").reshape(rows, cols)
    values = torch.where(values % 2 == 0, values, -values)
    inputs = [values.to(dtype=dtype)
              for dtype in (torch.int32, torch.float32)]
    outputs = [torch.empty_like(value) for value in inputs]

    noncontiguous = torch.empty(
        cols, rows, dtype=torch.float32, device="npu").transpose(0, 1)
    try:
        ModelBuilder().make_abs(noncontiguous, torch.empty_like(noncontiguous))
    except AssertionError:
        pass
    else:
        raise AssertionError("make_abs must reject non-contiguous tensors")

    inputs[1][0, 0] = -0.0

    builder = ModelBuilder()
    for input, output in zip(inputs, outputs):
        builder.make_abs(input, output)
    _, op_src = compile_exported(builder)
    assert "abs_compute(ios, args, tileid, tilecnt" in op_src
    assert "if dispatch_type == 0:" in builder._dsl_src
    assert "if dispatch_type == 1:" in builder._dsl_src
    builder.run(device_id=device_id)
    for input, output in zip(inputs, outputs):
        torch.testing.assert_close(output, torch.abs(input), atol=0, rtol=0)
    assert not torch.signbit(outputs[1][0, 0])
    print(f"[PASS] abs precision check passed ({rows}x{cols}, int32/float32)")


if __name__ == "__main__":
    main()
