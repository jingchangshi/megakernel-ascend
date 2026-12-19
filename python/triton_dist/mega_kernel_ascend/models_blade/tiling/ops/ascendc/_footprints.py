# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Access windows for the bundled AscendC entry points.

These decode device scheduling, not the host tiler's suggested TM/TN. A
strided worker can visit disjoint blocks; the footprint is their bounding
box because TileFootprint currently represents one rectangle only.
"""
from functools import lru_cache
from math import prod

from ...types import TileFootprint, cdiv


def flat_window(shape, start, stop):
    """Bound a contiguous flat interval in a row-major logical shape."""
    return TileFootprint.from_flat_interval(shape, start, stop)


def bounding_box(windows, ndim):
    """Union rectangles conservatively, retaining empty/idle workers."""
    windows = [w for w in windows if all(s > 0 for s in w.sizes)]
    if not windows:
        return TileFootprint((0,) * ndim, (0,) * ndim)
    start = tuple(min(w.start_indices[d] for w in windows) for d in range(ndim))
    end = tuple(max(w.start_indices[d] + w.sizes[d] for w in windows)
                for d in range(ndim))
    return TileFootprint(start, tuple(b - a for a, b in zip(start, end)))


def swizzle_coord(task, rows, cols, direction):
    """Catlass GemmIdentityBlockSwizzle<3, direction>::GetBlockCoord."""
    inner = task % (rows * cols)
    if direction == 0:
        group, local = divmod(inner, 3 * cols)
        height = min(3, rows - 3 * group)
        m, n = 3 * group + local % height, local // height
        if group % 2:
            n = cols - n - 1
    else:
        group, local = divmod(inner, 3 * rows)
        width = min(3, cols - 3 * group)
        m, n = local // width, 3 * group + local % width
        if group % 2:
            m = rows - m - 1
    return m, n


@lru_cache(maxsize=512)
def catlass_window(m, n, bm, bn, workers, tile_id, direction, batches=1,
                   *, row_major=False):
    """Bound every block visited by loopIdx = tileId; loopIdx += tileN."""
    rows, cols = cdiv(m, bm), cdiv(n, bn)
    per_batch = rows * cols
    windows = []
    for task in range(tile_id, batches * per_batch, workers):
        mi, ni = (divmod(task % per_batch, cols) if row_major
                  else swizzle_coord(task, rows, cols, direction))
        windows.append(TileFootprint(
            (task // per_batch, mi * bm, ni * bn),
            (1, min(bm, m - mi * bm), min(bn, n - ni * bn))))
    return bounding_box(windows, 3)


def catlass_matmul_footprint(resolved, tile_id, tensor, *, role, index,
                             variant):
    """Basic/MX/StridedBatchedMatmulTla operand windows in physical axes."""
    a = resolved.runtime.args
    m, n, k = (int(a[name]) for name in ("M", "N", "K"))
    bm, bn, direction, batches = 64, 128, 1, 1
    if variant == "transpose":
        bn, batches = 256, int(a["numBatchs"])
        direction = 0 if m > n else 1
    elif variant == "fp8_transB":
        # Each exact-TN branch uses Shape<16, TN, TK>; TM may be a tail.
        bm, bn = 16, int(a["TN"])
        direction = 0 if m > n else 1
    elif variant == "fp8_nz":
        # tiled_matmulA5_fp8_impl uses L1TileShape<16, 64, 2048> with GemmIdentityBlockSwizzle.
        bm, bn = 16, 64
        direction = 0 if m > n else 1
    elif variant in ("rowmajor", "columnmajor", "f32_bf16"):
        # The current matmulA5 entry points all use M=16 and
        # RowMajorBlockScheduler. Use the vendor-returned TN so the host
        # grid and this footprint share exactly the same decomposition. For
        # M<=16 the kernel still uses one masked M block, so bm=16 remains
        # equivalent to the returned TM for the accessed range.
        bm = 16
        bn = int(a["TN"])
        if bn <= 0:
            bn = 128  # N<16 tail dispatched through L1ConfigN128.
    window = catlass_window(m, n, bm, bn, int(resolved.tilecnt),
                            int(tile_id), direction, batches,
                            row_major=variant in ("rowmajor", "columnmajor", "f32_bf16"))
    batch, row, col = window.start_indices
    nb, nr, nc = window.sizes
    shape = tuple(int(v) for v in tensor.shape)
    if not nb:
        return TileFootprint((0,) * len(shape), (0,) * len(shape))
    if variant == "transpose":
        if role == "output" and index == 0 and shape == (m, batches, n):
            return TileFootprint((row, batch, col), (nr, nb, nc))
        if role == "input" and index == 0 and shape == (m, batches, k):
            return TileFootprint((row, batch, 0), (nr, nb, k))
        if role == "input" and index == 1 and shape == (batches, k, n):
            return TileFootprint((batch, 0, col), (nb, k, nc))
    else:
        if role == "output" and index == 0 and shape == (m, n):
            return TileFootprint((row, col), (nr, nc))
        if role == "input" and index == 0 and shape == (m, k):
            return TileFootprint((row, 0), (nr, k))
        if role == "input" and index == 1:
            if variant == "fp8_nz" and len(shape) == 4 and shape[0] * shape[3] == n:
                first, last = col // shape[3], cdiv(col + nc, shape[3])
                return TileFootprint((first, 0, 0, 0),
                                     (last - first,) + shape[1:])
            if variant == "rowmajor" and shape == (k, n):
                return TileFootprint((0, col), (k, nc))
            if variant not in ("rowmajor", "fp8_nz") and shape == (n, k):
                return TileFootprint((col, 0), (nc, k))
        if role == "input" and variant in ("fp8_transB", "fp8_nz") and index in (2, 3):
            # MakeMxScaleLayout packs pairs of K/32 scales within each row.
            rows, start, count = (m, row, nr) if index == 2 else (n, col, nc)
            width = cdiv(cdiv(k, 32), 2) * 2
            if shape and shape[0] == rows and prod(shape[1:]) == width:
                return TileFootprint((start,) + (0,) * (len(shape) - 1),
                                     (count,) + shape[1:])
    # A different view needs conservative ordering until byte-coordinate
    # footprints are available; never reinterpret an unknown physical layout.
    return None
