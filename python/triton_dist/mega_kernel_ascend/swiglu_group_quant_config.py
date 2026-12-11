# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host port of the AscendC SwiGLU MX Register/DoOpTiling geometry."""
from dataclasses import dataclass
from functools import lru_cache


VENDOR_UB_BYTES = 253952
MX_GROUP = 32


def _cdiv(n, d):
    return (n + d - 1) // d


def _round_up(n, align):
    return _cdiv(n, align) * align


def vendor_ub_bytes(rows, cols, *, has_weight=False, output_origin=True):
    """CalcMxQuantTotalSize for quantMode=1, including both queue slots."""
    bf16_queue = 4 * rows * _round_up(cols, 16)
    return (2 * bf16_queue                              # gate and up
            + 2 * rows * _round_up(cols, 32)            # E4M3
            + 2 * _round_up(rows * _cdiv(cols, 32), 32)  # compact E8M0
            + 4 * rows * _round_up(cols, 8)             # FP32 result
            + 4 * rows * _round_up(_cdiv(cols, 8), 8)   # reciprocal scratch
            + (8 * _round_up(rows, 8) if has_weight else 0)
            + (bf16_queue if output_origin else 0))


@dataclass(frozen=True)
class VendorWindow:
    row_factor: int
    d_factor: int
    d_loop: int
    tail_d_factor: int


@lru_cache(maxsize=128)
def vendor_window(rows, cols):
    """Port the observed DoOpTiling path for the registered BF16/MX op.

    dFactor starts at zero in SwigluGroupQuantTilingData. The first UB test
    thus succeeds and SetFullDTiling runs, even when a real full-width row
    exceeds the budget. The row search has a floor of one in AscendC.
    """
    if rows <= 0 or cols <= 0:
        raise ValueError("SwiGLU group quant requires positive M and N")

    lo, hi = 1, rows
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if vendor_ub_bytes(mid, cols) <= VENDOR_UB_BYTES:
            lo = mid
        else:
            hi = mid - 1
    return VendorWindow(lo, cols, 1, cols)


def expert_tiles(experts, requested=32):
    if min(experts, requested) < 1:
        raise ValueError("numGroups and expert_tile_count must be positive")
    return min(experts, requested)


def column_pass(cols, block_n):
    """Uniform compiler blocks + one padded tail within a vendor window."""
    full = cols // block_n * block_n
    tail = cols - full
    return full, max(MX_GROUP, 1 << (tail - 1).bit_length()) if tail else 0
