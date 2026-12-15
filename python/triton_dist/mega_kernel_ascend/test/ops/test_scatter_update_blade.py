# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel smoke: make_scatter_update -> static tiling -> codegen.
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_scatter_update_blade
# CONDITION: ASCEND

import os
import struct
from types import SimpleNamespace

import torch

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.scatter_update import SCATTER_UPDATE
from triton_dist.mega_kernel_ascend.models_blade.tiling.plan import PlanError
from triton_dist.mega_kernel_ascend.models_blade.tiling.types import TilingRequest


M, N, K = 543104, 128, 8
TILE_ROWS = 2
# (columns, updates, tile rows, BLOCK_M pin, expected BLOCK_M).
# Use multiple distinct destinations so row/column stride errors are visible.
CASES = (
    (128, 8, 2, None, 2),
    (257, 1, 1, None, 1),
    (1, 1, 1, None, 1),
    (257, 3, 4, 1, 1),
    (1, 3, 4, 1, 1),
)


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None,
                  n=N, k=K, tile_rows=TILE_ROWS, block_m=2) -> None:
    """Check the call and update-row tiling without requiring an NPU."""
    if op_src is None:
        op_src = src
    resolved = builder.tiling_table()[0]
    assert "from triton_dist.mega_kernel_ascend.kernels import *" in src
    assert (
        "scatter_update_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M={block_m}, BLOCK_N=128, DATA_DTYPE=tl.bfloat16, "
        "INDEX_DTYPE=tl.int32)"
    ) in op_src
    assert "if dispatch_type == 0:" in src
    assert resolved.inner_block == {"BLOCK_M": block_m, "BLOCK_N": 128}
    assert resolved.tile_geometry == {"TILE_ROWS": tile_rows}
    assert resolved.tilecnt == (k + tile_rows - 1) // tile_rows
    assert struct.unpack("<3i", resolved.packed_args) == (k, n, tile_rows)


def test_codegen_cpu():
    """Check registration, in-place IO, and packed tiling without a device."""
    for n, k, tile_rows, pin, block_m in CASES:
        data = torch.empty(32, n, dtype=torch.bfloat16)
        indices = torch.empty(k, 1, dtype=torch.int32)
        updates = torch.empty(k, n, dtype=torch.bfloat16)
        builder = ModelBuilder()
        try:
            controls = {} if pin is None else {"tiling": TilingRequest(inner_block={"BLOCK_M": pin})}
            builder.make_scatter_update(data, indices, updates, TILE_ROWS=tile_rows, **controls)
            src = builder._code_generator.generate_code(builder._op_table)
            check_codegen(builder, src, n=n, k=k, tile_rows=tile_rows, block_m=block_m)
            assert builder._op_table[0].io_tensors == [[data, indices, updates], [data]]
        finally:
            builder.finalize()


def test_previous_policy_selection_is_rejected():
    """An old plan must not silently restore the eight-row minimum."""
    builder = ModelBuilder()
    spec = SCATTER_UPDATE
    record = SimpleNamespace(origin="plan", validation_key={
        "tiling_spec_key": spec.key,
        "policy_version": "v4-ascendc-geometry",
        "packed_fields": spec.contract.packed_layout.fields,
    })
    try:
        try:
            builder._decide_from_selection_source(
                "scatter_update", spec, spec.contract, None,
                ("scatter_update", 0), record, None)
        except PlanError as error:
            assert "policy_version" in str(error)
        else:
            raise AssertionError("the previous scatter policy must be rejected")
    finally:
        builder.finalize()


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)

    test_codegen_cpu()
    test_previous_policy_selection_is_rejected()
    for n, k, tile_rows, pin, block_m in CASES:
        m = M if k == 8 else 513
        destinations = ([0, 3, 127, 4096, 65535, 131072, 400000, m - 1]
                        if k == 8 else [m - 1, 0, 127][:k])
        data = torch.randn(m, n, dtype=torch.bfloat16, device="npu")
        data_before = data.clone()
        indices = torch.tensor(destinations, dtype=torch.int32, device="npu").reshape(k, 1)
        updates = torch.randn(k, n, dtype=torch.bfloat16, device="npu")
        builder = ModelBuilder()
        try:
            controls = {} if pin is None else {"tiling": TilingRequest(inner_block={"BLOCK_M": pin})}
            builder.make_scatter_update(data, indices, updates, TILE_ROWS=tile_rows, **controls)
            src, op_src = compile_exported(builder)
            check_codegen(builder, src, op_src=op_src,
                          n=n, k=k, tile_rows=tile_rows, block_m=block_m)
            builder.run(device_id=device_id)
            ref = data_before.clone()
            ref[indices[:, 0].long(), :] = updates
            torch.testing.assert_close(data, ref, atol=0, rtol=0)
            print(f"[PASS] scatter_update M={m} N={n} K={k} TILE_ROWS={tile_rows} "
                  f"BLOCK_M={block_m} atol=0 rtol=0", flush=True)
        finally:
            builder.finalize()


if __name__ == "__main__":
    main()
