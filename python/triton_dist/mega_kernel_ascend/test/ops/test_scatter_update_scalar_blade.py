# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel smoke: make_scatter_update_scalar -> static tiling -> run.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_scatter_update_scalar_blade
# CONDITION: ASCEND

import os
import struct

import torch

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


M, N = 53, 257
TILE_ROWS, BLOCK_M, BLOCK_N = 7, 32, 256

BASE_DTYPE_CASES = (
    ("fp16", torch.float16, 0, "tl.float16"),
    ("bf16", torch.bfloat16, M - 1, "tl.bfloat16"),
    ("fp32", torch.float32, -1, "tl.float32"),
    ("int8", torch.int8, -M, "tl.int8"),
    ("uint8", torch.uint8, 17, "tl.uint8"),
    ("int32", torch.int32, -17, "tl.int32"),
    ("int64", torch.int64, 31, "tl.int64"),
)


def dtype_cases():
    cases = list(BASE_DTYPE_CASES)
    fp8_families = (
        ("fp8_e4m3", ("float8_e4m3fn", "float8_e4m3fnuz"), 5),
        ("fp8_e8m0", ("float8_e8m0fnu",), -2),
    )
    for label, dtype_names, index in fp8_families:
        dtype = next(
            (getattr(torch, name) for name in dtype_names if hasattr(torch, name)),
            None,
        )
        if dtype is None:
            print(f"[SKIP] {label}: this PyTorch build does not expose the dtype")
            continue
        cases.append((label, dtype, index, "tl.uint8"))
    return cases


def make_input(shape, dtype, label):
    if label.startswith("fp8_"):
        raw = torch.randint(0, 256, shape, dtype=torch.uint8, device="npu")
        return raw.view(dtype)
    if dtype in (torch.float16, torch.bfloat16, torch.float32):
        return torch.randn(shape, dtype=dtype, device="npu")
    if dtype == torch.uint8:
        return torch.randint(0, 256, shape, dtype=dtype, device="npu")
    return torch.randint(-100, 101, shape, dtype=dtype, device="npu")


def check_codegen(builder: ModelBuilder, src: str, cases, *, op_src=None) -> None:
    """Validate dtype specialization and the packed runtime ABI."""
    if op_src is None:
        op_src = src
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert "scatter_update_scalar_compute(ios, args, tileid, tilecnt" in op_src
    for dtype_expr in {case[3] for case in cases}:
        assert f"DTYPE={dtype_expr}" in op_src

    for op_id, (_, _, index, _) in enumerate(cases):
        resolved = builder.tiling_table()[op_id]
        assert resolved.inner_block == {
            "BLOCK_M": BLOCK_M,
            "BLOCK_N": BLOCK_N,
        }
        assert resolved.tile_geometry == {"TILE_ROWS": TILE_ROWS}
        assert resolved.tilecnt == (M + TILE_ROWS - 1) // TILE_ROWS
        assert struct.unpack("<4i", resolved.packed_args) == (
            index,
            M,
            N,
            TILE_ROWS,
        )


def main() -> None:
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)

    cases_to_run = dtype_cases()
    cases = []
    for label, dtype, index, _ in cases_to_run:
        data = make_input((M, N), dtype, label)
        updates = make_input((1, N), dtype, label)
        output = torch.empty_like(data)
        output.view(torch.uint8).fill_(0xA5)
        expected = data.clone()
        expected[index, :] = updates[0, :]
        cases.append((label, data, updates, output, expected, index))

    builder = ModelBuilder()
    for _, data, updates, output, _, index in cases:
        builder.make_scatter_update_scalar(
            data,
            updates,
            output,
            index=index,
            TILE_ROWS=TILE_ROWS,
            BLOCK_N=BLOCK_N,
        )
    src, op_src = compile_exported(builder)
    check_codegen(builder, src, cases_to_run, op_src=op_src)
    builder.run(device_id=device_id)

    for label, _, _, output, expected, _ in cases:
        assert torch.equal(output.view(torch.uint8), expected.view(torch.uint8)), (
            f"{label} output differs from the expected raw storage"
        )
    builder.finalize()
    tested_dtypes = ", ".join(case[0] for case in cases_to_run)
    print(f"[PASS] scatter_update_scalar passed for: {tested_dtypes}")


if __name__ == "__main__":
    main()
