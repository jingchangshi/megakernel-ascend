# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for fused add plus RMS normalization."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

from ..types import (
    ResourceEstimate,
    TilingRequest,
    WorkEstimate,
    cdiv,
    TilingSelection,
    normalize_request,
)
from ..hardware import fits_hardware
from ._base import RowTilingSpec
from ._contracts import row_contract
from ._selection import fixed_selection


def _matching_blocks(request, contract, candidates):
    pins = normalize_request(request, contract).inner_block or {}
    result = []
    for block in candidates:
        if all(block[name] == value for name, value in pins.items()) and block not in result:
            result.append(block)
    if not result:
        raise ValueError(f"Unavailable InnerBlock pins: {dict(pins)}")
    return tuple(result)


ROW_REDUCE_V1 = row_contract()


def reduction_mode(rows: int, width: int) -> int:
    """Preserve the validated GLM modes and the general accumulation order."""
    if width == 6144:
        return 1 if rows <= 16 else 2
    return 0


@dataclass(frozen=True)
class AddRMSNormSpec(RowTilingSpec):
    """Row-reduce scheduling and resident UB model for add_rms_norm."""

    key = "add_rms_norm.rows"
    policy_version = "v9-operator-defaults"
    contract = ROW_REDUCE_V1
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 2})
    default_configs = ()
    _row_tiles = (1, 2, 4, 8, 16)
    _include_default_candidate = True

    def _default_geometry(self, problem):
        # AscendC computes blockFactor from at most 16 workers.
        rows, _ = self._validate_problem(problem)
        return {"TILE_ROWS": cdiv(rows, 16)}

    def _geometry_candidates(self, problem, inner_block):
        return (self._default_geometry(problem),)

    def _recorded_selection(self, problem):
        """Use the matched 64-lane reduction for full resident rows on A5."""
        rows, width = self._validate_problem(problem)
        if not reduction_mode(rows, width):
            return None
        block = self._inner_block(problem)
        geometry = self._default_geometry(problem)
        if problem.hardware is None or (problem.hardware.ub_bytes or 0) < 512 * 1024:
            return None
        if not fits_hardware(problem.hardware, self.estimate_resources(problem, block))[0]:
            return None
        return TilingSelection(block, geometry)

    def generate_tile_geometries(self, problem, inner_block, request):
        recorded = self._recorded_selection(problem)
        if recorded is not None and not request.inner_block and not request.tile_geometry:
            # Automatic selection uses the measured pair. Other blocks remain
            # available to explicit requests and config-driven searches.
            return ((recorded.tile_geometry,) if dict(inner_block) == dict(recorded.inner_block)
                    else ())
        return super().generate_tile_geometries(problem, inner_block, request)

    def _validate_problem(self, problem):
        """Validate the exact tensor ABI consumed by the fused kernel."""
        if len(problem.inputs) != 3 or len(problem.outputs) != 3:
            raise ValueError(
                f"{self.key} expects three inputs (x1, x2, gamma) and "
                f"three outputs (y, x, rstd), got {len(problem.inputs)} "
                f"inputs and {len(problem.outputs)} outputs")

        x1, x2, gamma = problem.inputs
        y, x, rstd = problem.outputs
        if x1.ndim != 2:
            raise ValueError(
                f"{self.key} expects rank-2 x1, got {tuple(x1.shape)}")
        m, n = map(int, x1.shape)
        if m <= 0 or n <= 0:
            raise ValueError(
                f"{self.key} requires positive M and N, got M={m}, N={n}")

        expected_shapes = (
            ("x2", x2, (m, n)),
            ("gamma", gamma, (n,)),
            ("y", y, (m, n)),
            ("x", x, (m, n)),
            ("rstd", rstd, (m, 1)),
        )
        for name, tensor, expected in expected_shapes:
            actual = tuple(int(value) for value in tensor.shape)
            if actual != expected:
                raise ValueError(
                    f"{self.key} expects {name} shape {expected}, got {actual}")

        expected_dtypes = (
            ("x1", x1, "bfloat16"),
            ("x2", x2, "bfloat16"),
            ("gamma", gamma, "bfloat16"),
            ("y", y, "bfloat16"),
            ("x", x, "bfloat16"),
            ("rstd", rstd, "float32"),
        )
        for name, tensor, expected in expected_dtypes:
            actual = str(getattr(tensor, "dtype", "")).lower()
            if actual.rsplit(".", 1)[-1] != expected:
                raise TypeError(
                    f"{self.key} expects {name} dtype {expected}, got {actual}")
            contiguous = getattr(tensor, "is_contiguous", None)
            if callable(contiguous) and not contiguous():
                raise ValueError(f"{self.key} requires contiguous {name}")

        tensors = tuple(
            tensor for tensor in (x1, x2, gamma, y, x, rstd)
            if not getattr(tensor, "_shape_only", False)
        )
        devices = [getattr(tensor, "device", None) for tensor in tensors]
        known_devices = [device for device in devices if device is not None]
        if known_devices and (
            len(known_devices) != len(devices)
            or any(device != known_devices[0] for device in known_devices[1:])
        ):
            raise ValueError(
                f"{self.key} requires all inputs and outputs on the same "
                f"device, got {devices}")
        return m, n

    def _inner_block(self, problem):
        rows, width = self._validate_problem(problem)
        block_m = min(32, 1 << (max(rows, 1) - 1).bit_length())
        if width == 6144 and rows <= 16:
            block_m = 1
        block = {"BLOCK_M": block_m,
                 "BLOCK_N": 64 if reduction_mode(rows, width) else 128}
        while problem.hardware is not None and block["BLOCK_M"] > 1 and not fits_hardware(
                problem.hardware, self.estimate_resources(problem, block))[0]:
            block["BLOCK_M"] //= 2
        return block

    def baseline(self, problem, request):
        recorded = self._recorded_selection(problem)
        blocks = self.generate_inner_blocks(problem, request)
        inner = (recorded.inner_block if recorded is not None
                 and recorded.inner_block in blocks else blocks[0])
        geometry = (recorded.tile_geometry if recorded is not None
                    and dict(inner) == dict(recorded.inner_block) else self._default_geometry(problem))
        return fixed_selection(request, self.contract, inner, geometry)

    def generate_inner_blocks(self, problem, request):
        rows, width = self._validate_problem(problem)
        baseline = self._inner_block(problem)
        candidates = [baseline]
        if reduction_mode(rows, width) != 1:
            candidates.extend({"BLOCK_M": block_m, "BLOCK_N": baseline["BLOCK_N"]}
                              for block_m in (1, 2, 4, 8, 16)
                              if block_m < baseline["BLOCK_M"])
            if reduction_mode(rows, width) == 2:
                candidates.extend(
                    {"BLOCK_M": block_m, "BLOCK_N": block_n}
                    for block_n in (128, 256, 512)
                    for block_m in (1, 2, 4, 8, 16)
                    if block_m <= baseline["BLOCK_M"])
                candidates.append({"BLOCK_M": 1, "BLOCK_N": 1 << (width - 1).bit_length()})
        if problem.hardware is not None:
            candidates = [block for block in candidates if fits_hardware(
                problem.hardware, self.estimate_resources(problem, block))[0]]
        return _matching_blocks(request, self.contract, candidates)

    def resolve(self, problem, selection):
        if dict(selection.inner_block) not in self.generate_inner_blocks(problem, TilingRequest()):
            raise ValueError("add_rms_norm InnerBlock does not match an available row block")
        return super().resolve(problem, selection)

    def estimate_resources(self, problem, inner_block):
        """Estimate resident FP32 intermediates, metadata, and reduction state."""
        problem_rows, width = self._validate_problem(problem)
        rows = int(inner_block["BLOCK_M"])
        cols = int(inner_block["BLOCK_N"])
        depth = int(self.buffer_depths["ub"])
        cells = rows * cols
        # Cover the TLA allocations even for narrow explicit block pins.
        # Retain the compiled block budget for hardware filtering.
        resident_bytes = (14 * width + 256 if reduction_mode(problem_rows, width)
                          else 12 * cols + 256)
        if reduction_mode(problem_rows, width) == 2 and cols >= width:
            # Resident path keeps the FP32 residual live through reduction;
            # estimate its vector state separately from the chunked path.
            return ResourceEstimate(
                engine=self.engine,
                ub_bytes=max(resident_bytes, cells * 20 + cols * 4 + rows * 64 * 4),
                aiv_parallelism_limit=(
                    problem.hardware.aiv_count if problem.hardware else None))
        converted_inputs = cells * 2 * 4
        fp32_intermediates = cells * 3 * 4
        cell_metadata = cells * (8 + 1)
        column_state = cols * (4 + 8 + 1)
        pipelined = (
            converted_inputs + fp32_intermediates
            + cell_metadata + column_state
        )
        # Conservatively include lane accumulators and scalar reduction state.
        reduction_state = cells * 4 + rows * 2 * 4
        row_metadata = rows * (8 + 1)
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=max(resident_bytes, pipelined * depth + reduction_state + row_metadata),
            aiv_parallelism_limit=(
                problem.hardware.aiv_count if problem.hardware else None),
        )

    def estimate_work(self, problem, selection, runtime):
        m, n = self._validate_problem(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        block_m = int(selection.inner_block["BLOCK_M"])
        chunk = int(selection.inner_block["BLOCK_N"])
        padded_n = cdiv(n, chunk) * chunk
        full_tiles, tail_rows = divmod(m, tile_rows)
        executed_rows = full_tiles * cdiv(tile_rows, block_m) * block_m
        if tail_rows:
            executed_rows += cdiv(tail_rows, block_m) * block_m
        # The kernel traverses N twice: add/reduce/store, then normalize/store.
        logical = 2 * m * n
        executed = 2 * executed_rows * padded_n
        tile_volume = (
            2 * cdiv(min(m, tile_rows), block_m) * block_m * padded_n
        )
        return WorkEstimate(
            logical_work=logical,
            executed_work=executed,
            tile_volume=tile_volume,
            padding=executed - logical,
        )


ADD_RMS_NORM = AddRMSNormSpec()
TILING_SPECS = (ADD_RMS_NORM,)
