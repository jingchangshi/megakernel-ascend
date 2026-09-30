# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for the AscendC-route add_rms_norm (bitcode entry).

Transparent-forward design: the vendor tiling logic (mode selection,
tilingkey encoding, ubFactor/rowFactor derivation) lives ONLY in the C++
AddRmsNormTilingFunc. resolve() calls the ext and forwards its field
values verbatim -- Python mirrors nothing. Consequence: the prebuilt ext
is REQUIRED at model build time for this op (a pinned TILE_ROWS cannot
substitute for it; the geometry is mode-coupled and only the ext can
produce a consistent field set).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from types import MappingProxyType

from ...types import (
    ResourceEstimate,
    RuntimeTiling,
    TilingProblem,
    TilingSelection,
    cdiv,
)
from .._base import RowTilingSpec
from ._contracts import ascendc_add_rms_norm_contract
from ._ext_loader import load_op_tiling_ext, make_ctx

ASCENDC_ADD_RMS_NORM_V1 = ascendc_add_rms_norm_contract()

_DEFAULT_EPSILON = 1e-5


def _f32_bits(value: float) -> int:
    """IEEE-754 bit pattern of a float32, as a signed int32.

    The device struct carries native floats but PackedLayout is
    int32-only: pack the bit pattern verbatim and the device reads the
    same four bytes back as float.
    """
    return struct.unpack("<i", struct.pack("<f", float(value)))[0]


@dataclass(frozen=True)
class AscendCAddRmsNormRowsSpec(RowTilingSpec):
    """Row-window scheduling whose packed args are AddRmsNormForwardTilingData.
    """

    key = "ascendc_add_rms_norm.rows"
    policy_version = "v1"
    contract = ASCENDC_ADD_RMS_NORM_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    # No compiled inner block: the AscendC entry is vendor bitcode and the
    # codegen ignores inner_block entirely (contract declares none).
    fixed_inner_block = MappingProxyType({})
    _row_tiles = (1, 2, 4, 8, 16, 32, 64)

    def resolve(
        self, problem: TilingProblem, selection: TilingSelection
    ) -> RuntimeTiling:
        """Forward the ext's tiling fields verbatim and derive the tile count.

        The ext is called with the same context make_ascendc_add_rms_norm
        used to pin TILE_ROWS (same inputs -> same fields, idempotent).
        Geometry is vendor-owned: the selection's TILE_ROWS is pinned BY
        make_* to the ext's own blockFactor, so the record and the packed
        args agree by construction.
        """
        del selection  # geometry is vendor-owned; see class docstring
        epsilon = float(problem.semantic_attrs.get("epsilon", _DEFAULT_EPSILON))
        ctx = make_ctx("add_rms_norm", list(problem.inputs),
                       list(problem.outputs), attrs={"epsilon": epsilon})
        ext = load_op_tiling_ext("add_rms_norm")
        td, _ = ext.add_rms_norm_tiling(ctx)
        return RuntimeTiling(
            args={
                "M": int(td.numRow),
                "N": int(td.numCol),
                "TILE_ROWS": int(td.blockFactor),
                "rowFactor": int(td.rowFactor),
                "ubFactor": int(td.ubFactor),
                "epsilon": _f32_bits(td.epsilon),
                "avgFactor": _f32_bits(td.avgFactor),
                "tilingkey": int(td.tilingkey),
            },
            tilecnt=cdiv(int(td.numRow), int(td.blockFactor)),
        )

    def estimate_resources(self, problem, inner_block):
        """Conservative UB model: the vendor modes vary, so bound by the
        device UB size rather than mirroring the mode logic."""
        del inner_block, problem
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=192 * 1024,
            aiv_parallelism_limit=None,
        )


ASCENDC_ADD_RMS_NORM_ROWS = AscendCAddRmsNormRowsSpec()
TILING_SPECS = (ASCENDC_ADD_RMS_NORM_ROWS,)
