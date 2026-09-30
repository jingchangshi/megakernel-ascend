# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Run: python -m pytest triton_dist.mega_kernel_ascend.test.ops.test_add_tiling_cpp -q
# Host-side checks for the C++ AddTilingFunc pybind path.

# These tests do not initialize an NPU: the tiling function is pure host-side

import pytest
import torch

from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.ascendc import (
    load_op_tiling_ext,
    make_ctx,
)


@pytest.fixture(scope="module")
def ext():
    return load_op_tiling_ext("add")


def _ctx(ext, x1_shape, x1_dtype, x2_shape, x2_dtype):
    ctx = ext.OpTilingContext()
    ctx.type = "add"

    def desc(shape, dtype):
        d = ext.TensorDesc()
        d.shape = list(shape)
        d.set_dtype(int(dtype))
        return d

    ctx.inputs = [desc(x1_shape, x1_dtype), desc(x2_shape, x2_dtype)]
    ctx.outputs = [desc(x1_shape, x1_dtype)]
    return ctx


# OpGraph DType enum values (op_graph.py): FP16=0, BF16=1, F32=2, I32=3, I64=4.
DTYPE_KEY = {0: 1, 1: 3, 2: 2, 3: 4, 4: 5}
ELEMENT_SIZE = {0: 2, 1: 2, 2: 4, 3: 4, 4: 8}


def test_abi_size(ext):
    # Five uint32 fields; the launch side relies on this layout.
    td, _ = ext.add_tiling(_ctx(ext, [1024, 768], 1, [1024, 768], 1))
    assert td.sizeof == 20
    assert len(td.pack()) == 20


def test_same_shape_tiling(ext):
    # 1024 rows over 24 cores -> cdiv(1024, 24) = 43 rows per tile.
    td, tiles = ext.add_tiling(_ctx(ext, [1024, 768], 1, [1024, 768], 1))
    assert (td.numRow, td.numCol, td.blockRows) == (1024, 768, 43)
    assert td.x2Broadcast == 0
    assert td.dtypeKey == DTYPE_KEY[1]
    assert tiles == [{"outputName": "y", "sizes": [43, 768]}]


def test_few_rows_one_tile(ext):
    # M <= 24: every tile takes one row block, a single tile covers M rows.
    td, _ = ext.add_tiling(_ctx(ext, [16, 512], 0, [16, 512], 0))
    assert td.blockRows == 1
    assert td.x2Broadcast == 0
    assert td.dtypeKey == DTYPE_KEY[0]


def test_broadcast_2d(ext):
    td, _ = ext.add_tiling(_ctx(ext, [1024, 768], 2, [1, 768], 2))
    assert td.x2Broadcast == 1


def test_broadcast_1d(ext):
    td, _ = ext.add_tiling(_ctx(ext, [1024, 768], 4, [768], 4))
    assert td.x2Broadcast == 2
    assert td.dtypeKey == DTYPE_KEY[4]


@pytest.mark.parametrize("dtype", [0, 1, 2, 3, 4])
def test_dtype_mapping(ext, dtype):
    td, _ = ext.add_tiling(_ctx(ext, [128, 128], dtype, [128, 128], dtype))
    assert td.dtypeKey == DTYPE_KEY[dtype]


def test_row_too_large(ext):
    # N * elementSize must fit a 64KB local buffer.
    with pytest.raises(RuntimeError, match="64KB"):
        ext.add_tiling(_ctx(ext, [4, 64 * 1024], 2, [4, 64 * 1024], 2))


def test_shape_mismatch(ext):
    with pytest.raises(RuntimeError, match="mismatch"):
        ext.add_tiling(_ctx(ext, [8, 128], 1, [8, 256], 1))


def test_unsupported_dtype(ext):
    # DType 9 = UNKNOWN: the real bundle's AddTilingFunc has no else-throw
    # on its dtype chain -- unknown dtype silently falls back to the BF16
    # default (dtypeKey=3), matching the vendor source.
    td, _ = ext.add_tiling(_ctx(ext, [8, 128], 9, [8, 128], 9))
    assert td.dtypeKey == 3


def test_pack_roundtrip_and_reentry(ext):
    # pack() bytes feed back through tiling_data= and preserve fields.
    ctx = _ctx(ext, [64, 256], 3, [1, 256], 3)
    td, _ = ext.add_tiling(ctx)
    raw = td.pack()
    td2, _ = ext.add_tiling(ctx, raw)
    assert td2.pack() == raw
    assert (td2.numRow, td2.blockRows, td2.x2Broadcast) == (
        td.numRow, td.blockRows, td.x2Broadcast)


def test_make_ctx_matches_manual(ext):
    # make_ctx builds the same context the manual helper above does.
    lhs = torch.zeros(1024, 768, dtype=torch.bfloat16)
    rhs = torch.zeros(1024, 768, dtype=torch.bfloat16)
    out = torch.zeros(1024, 768, dtype=torch.bfloat16)
    ctx = make_ctx("add", [lhs, rhs], [out])
    td, _ = ext.add_tiling(ctx)
    manual = _ctx(ext, [1024, 768], 1, [1024, 768], 1)
    td_m, _ = ext.add_tiling(manual)
    assert td.pack() == td_m.pack()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
