# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Pure L1-A tiling math, ABI validation helpers, resource checks, and deterministic scoring."""
from __future__ import annotations

from fractions import Fraction
import math
import struct
from typing import Iterable, Mapping, Optional, Sequence

from ..target.spec import DType, Layout, TargetSpec, default_strides
from .contracts import (
    AccessWindow,
    RegionProblem,
    RegionTensor,
    ResourceFootprint,
    UnsupportedRegion,
)

UTILIZATION_BUCKETS = 16


def cdiv(a: int, b: int) -> int:
    if b <= 0:
        raise ValueError(f"cdiv divisor must be positive, got {b}")
    return (int(a) + int(b) - 1) // int(b)


def pack_u32_args(values: Sequence[int]) -> bytes:
    """Pack runtime tiling scalars into little-endian uint32 ABI words."""
    return struct.pack(f"<{len(values)}I", *(int(v) for v in values))


def tensor_nbytes(t: RegionTensor) -> int:
    return math.prod(t.shape) * t.dtype.element_size


def is_contiguous_row_major(t: RegionTensor) -> bool:
    if t.layout is not Layout.ROW_MAJOR:
        return False
    if t.strides is None:
        return True
    return t.strides == default_strides(t.shape, Layout.ROW_MAJOR)


def check_contiguous_io(problem: RegionProblem) -> Optional[UnsupportedRegion]:
    for idx, t in enumerate(problem.inputs):
        if not is_contiguous_row_major(t):
            return UnsupportedRegion(
                problem.region_id,
                problem.op,
                f"input[{idx}] ({t.name}) must be contiguous row-major (layout={t.layout}, strides={t.strides})",
                "layout_abi",
            )
    for idx, t in enumerate(problem.outputs):
        if not is_contiguous_row_major(t):
            return UnsupportedRegion(
                problem.region_id,
                problem.op,
                f"output[{idx}] ({t.name}) must be contiguous row-major (layout={t.layout}, strides={t.strides})",
                "layout_abi",
            )
    return None


def check_dtypes(
    problem: RegionProblem,
    *,
    allowed_input_dtypes: Optional[Sequence[tuple[DType, ...]]] = None,
    allowed_output_dtypes: Optional[Sequence[tuple[DType, ...]]] = None,
) -> Optional[UnsupportedRegion]:
    if allowed_input_dtypes is not None:
        for idx, (t, allowed) in enumerate(zip(problem.inputs, allowed_input_dtypes)):
            if t.dtype not in allowed:
                return UnsupportedRegion(
                    problem.region_id,
                    problem.op,
                    f"input[{idx}] ({t.name}) dtype {t.dtype.name} not in {[d.name for d in allowed]}",
                    "dtype_abi",
                )
    if allowed_output_dtypes is not None:
        for idx, (t, allowed) in enumerate(zip(problem.outputs, allowed_output_dtypes)):
            if t.dtype not in allowed:
                return UnsupportedRegion(
                    problem.region_id,
                    problem.op,
                    f"output[{idx}] ({t.name}) dtype {t.dtype.name} not in {[d.name for d in allowed]}",
                    "dtype_abi",
                )
    return None


def check_constraint_keys(
    problem: RegionProblem,
    allowed_keys: Iterable[str],
) -> Optional[UnsupportedRegion]:
    allowed = set(allowed_keys) | {"provider", "moe_affinity"}
    unknown = sorted(set(problem.constraints) - allowed)
    if unknown:
        return UnsupportedRegion(
            problem.region_id,
            problem.op,
            f"unknown op_constraints key(s) {unknown}; allowed: {sorted(allowed)}",
            "unknown_constraint",
        )
    return None


def fits_target(target: TargetSpec, resources: ResourceFootprint) -> tuple[bool, str]:
    """Check on-chip capacity hard limits against TargetSpec."""
    required = (
        ("ub_bytes",)
        if resources.engine == "aiv"
        else ("l1_bytes", "l0a_bytes", "l0b_bytes", "l0c_bytes")
        if resources.engine == "aic"
        else ()
    )
    for field_name in required:
        if getattr(resources, field_name) is None:
            return False, f"resource footprint missing required {field_name}"
    for field_name in ("ub_bytes", "l1_bytes", "l0a_bytes", "l0b_bytes", "l0c_bytes"):
        used = getattr(resources, field_name)
        cap = getattr(target, field_name)
        if used is not None and used > cap:
            return False, f"{field_name}={used} exceeds capacity {cap}"
    return True, ""


def local_candidate_score(
    target: TargetSpec,
    engine: str,
    tile_count: int,
    tile_volume: int,
    padding: int,
    selection_key: tuple[tuple[str, int], ...],
) -> tuple:
    """Deterministic local candidate ordering matching baseline tiling/selector.py:242-270."""
    parallelism = target.aiv_count if engine == "aiv" else target.aic_count
    active = max(min(target.aic_count, parallelism), 1)
    waves = max(cdiv(tile_count, active), 1)
    utilization = Fraction(tile_count, waves * active)
    utilization_bucket = int(utilization * UTILIZATION_BUCKETS)
    return (
        -utilization_bucket,
        -int(tile_volume),
        int(padding),
        selection_key,
    )


def canonical_int_key(mapping: Mapping[str, int]) -> tuple[tuple[str, int], ...]:
    return tuple(sorted((str(k), int(v)) for k, v in mapping.items()))


def row_tile_windows(
    problem: RegionProblem,
    tile_count: int,
    tile_rows: int,
    rows: int,
    cols: int,
    *,
    broadcast_input_indices: frozenset[int] = frozenset(),
) -> tuple[AccessWindow, ...]:
    """Build exact per-tile row windows for row-parallel ops (weights/params broadcast)."""
    wins: list[AccessWindow] = []
    for tile_id in range(tile_count):
        r0 = tile_id * tile_rows
        r_ext = min(tile_rows, max(rows - r0, 0))
        for p_idx, inp in enumerate(problem.inputs):
            if p_idx in broadcast_input_indices or (len(inp.shape) < 2 and math.prod(inp.shape) != rows):
                wins.append(
                    AccessWindow(
                        port_index=p_idx,
                        role="read",
                        tile_id=tile_id,
                        byte_start=0,
                        byte_end=tensor_nbytes(inp),
                        exact=False,
                    )
                )
            else:
                in_cols = math.prod(inp.shape[1:]) if len(inp.shape) >= 2 else 1
                elem = inp.dtype.element_size
                b0 = r0 * in_cols * elem
                b1 = (r0 + r_ext) * in_cols * elem
                box_o = (r0, 0) if len(inp.shape) == 2 else ()
                box_e = (r_ext, inp.shape[1]) if len(inp.shape) == 2 else ()
                wins.append(
                    AccessWindow(
                        port_index=p_idx,
                        role="read",
                        tile_id=tile_id,
                        byte_start=b0,
                        byte_end=b1,
                        exact=bool(box_o),
                        box_offsets=box_o,
                        box_extents=box_e,
                    )
                )
        for p_idx, out in enumerate(problem.outputs):
            if len(out.shape) >= 2 and out.shape[0] == rows:
                out_cols = math.prod(out.shape[1:])
                elem = out.dtype.element_size
                b0 = r0 * out_cols * elem
                b1 = (r0 + r_ext) * out_cols * elem
                box_o = (r0, 0) if len(out.shape) == 2 else ()
                box_e = (r_ext, out.shape[1]) if len(out.shape) == 2 else ()
                wins.append(
                    AccessWindow(
                        port_index=p_idx,
                        role="write",
                        tile_id=tile_id,
                        byte_start=b0,
                        byte_end=b1,
                        exact=bool(box_o),
                        box_offsets=box_o,
                        box_extents=box_e,
                    )
                )
            else:
                wins.append(
                    AccessWindow(
                        port_index=p_idx,
                        role="write",
                        tile_id=tile_id,
                        byte_start=0,
                        byte_end=tensor_nbytes(out),
                        exact=False,
                    )
                )
    return tuple(wins)


def full_tensor_windows(problem: RegionProblem, tile_count: int) -> tuple[AccessWindow, ...]:
    """Conservative safe upper-bound access windows [0, nbytes) for each tile and port."""
    wins: list[AccessWindow] = []
    for tile_id in range(tile_count):
        for p_idx, inp in enumerate(problem.inputs):
            wins.append(
                AccessWindow(
                    port_index=p_idx,
                    role="read",
                    tile_id=tile_id,
                    byte_start=0,
                    byte_end=tensor_nbytes(inp),
                    exact=False,
                )
            )
        for p_idx, out in enumerate(problem.outputs):
            wins.append(
                AccessWindow(
                    port_index=p_idx,
                    role="write",
                    tile_id=tile_id,
                    byte_start=0,
                    byte_end=tensor_nbytes(out),
                    exact=False,
                )
            )
    return tuple(wins)


# ---------------------------------------------------------------------------
# Authoritative L1-A pure-tiler bridge (models_blade.tiling is L1-A).
# Eliminates any second approximate parameter table: tile count, packed_args,
# inner_block, candidate ranking, and exact footprints come from ONE source.
# ---------------------------------------------------------------------------

def _region_dtype_to_torch(dt: DType):
    import torch

    mapping = {
        DType.BF16: torch.bfloat16,
        DType.FP16: torch.float16,
        DType.FP32: torch.float32,
        DType.INT32: torch.int32,
        DType.INT64: torch.int64,
        DType.INT8: torch.int8,
        DType.UINT8: torch.uint8,
        DType.FP8_E4M3: torch.float8_e4m3fn,
        DType.FP8_E8M0: getattr(torch, "float8_e8m0fnu", torch.uint8),
    }
    return mapping[dt]


class _MetaTensor:
    """Lightweight pure-CPU tensor descriptor consumed by L1-A tiling plugins (zero device calls)."""

    __slots__ = ("shape", "dtype", "_strides", "_ptr", "_contig", "device")

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype,
        *,
        ptr: int,
        strides: Optional[tuple[int, ...]] = None,
        contiguous: bool = True,
    ) -> None:
        import torch

        self.shape = tuple(int(d) for d in shape)
        self.dtype = dtype
        self._ptr = int(ptr)
        self._contig = bool(contiguous)
        self.device = torch.device("cpu")
        if strides is not None:
            self._strides = tuple(int(s) for s in strides)
        else:
            st: list[int] = []
            acc = 1
            for d in reversed(self.shape):
                st.append(acc)
                acc *= max(d, 1)
            self._strides = tuple(reversed(st))

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def numel(self) -> int:
        return math.prod(self.shape) if self.shape else 1

    def element_size(self) -> int:
        return int(self.dtype.itemsize)

    def is_contiguous(self) -> bool:
        return self._contig

    def stride(self) -> tuple[int, ...]:
        return self._strides

    def data_ptr(self) -> int:
        return self._ptr

    def storage_offset(self) -> int:
        return 0


def _make_meta_tensors(
    inputs: Sequence[RegionTensor],
    outputs: Sequence[RegionTensor],
    *,
    alias_input_idx: Optional[int] = None,
) -> tuple[tuple[_MetaTensor, ...], tuple[_MetaTensor, ...]]:
    cursor = 0x100000
    in_metas: list[_MetaTensor] = []
    for t in inputs:
        tdt = _region_dtype_to_torch(t.dtype)
        nbytes = max(64, math.prod(t.shape) * t.dtype.element_size)
        in_metas.append(
            _MetaTensor(
                t.shape,
                tdt,
                ptr=cursor,
                strides=t.strides,
                contiguous=is_contiguous_row_major(t),
            )
        )
        cursor += ((nbytes + 255) // 256) * 256
    out_metas: list[_MetaTensor] = []
    for idx, t in enumerate(outputs):
        tdt = _region_dtype_to_torch(t.dtype)
        nbytes = max(64, math.prod(t.shape) * t.dtype.element_size)
        ptr = in_metas[alias_input_idx].data_ptr() if (alias_input_idx is not None and idx == 0) else cursor
        out_metas.append(
            _MetaTensor(
                t.shape,
                tdt,
                ptr=ptr,
                strides=t.strides,
                contiguous=is_contiguous_row_major(t),
            )
        )
        if ptr == cursor:
            cursor += ((nbytes + 255) // 256) * 256
    return tuple(in_metas), tuple(out_metas)


def _target_to_hardware_profile(target: TargetSpec):
    from ..tiling.hardware import HardwareProfile

    return HardwareProfile(
        name=target.name,
        ub_bytes=target.ub_bytes,
        l1_bytes=target.l1_bytes,
        l0a_bytes=target.l0a_bytes,
        l0b_bytes=target.l0b_bytes,
        l0c_bytes=target.l0c_bytes,
        aic_count=target.aic_count,
        aiv_count=target.aiv_count,
    )


def _project_plugin_windows(
    spec,
    resolved,
    problem: RegionProblem,
    in_metas: Sequence[_MetaTensor],
    out_metas: Sequence[_MetaTensor],
) -> tuple[AccessWindow, ...]:
    """Convert plugin TileFootprint boxes into exact or conservative AccessWindows."""
    tile_count = int(resolved.runtime.tilecnt)
    wins: list[AccessWindow] = []
    for tile_id in range(tile_count):
        for p_idx, (inp, meta) in enumerate(zip(problem.inputs, in_metas)):
            fp = spec.tile_footprint(resolved, tile_id, meta, role="input", index=p_idx)
            wins.append(_footprint_to_window(fp, p_idx, "read", tile_id, inp))
        for p_idx, (out, meta) in enumerate(zip(problem.outputs, out_metas)):
            fp = spec.tile_footprint(resolved, tile_id, meta, role="output", index=p_idx)
            wins.append(_footprint_to_window(fp, p_idx, "write", tile_id, out))
    return tuple(wins)


def _footprint_to_window(
    fp,
    port_index: int,
    role: str,
    tile_id: int,
    tensor: RegionTensor,
) -> AccessWindow:
    total_bytes = tensor_nbytes(tensor)
    if fp is None or getattr(fp, "is_whole", False) or not getattr(fp, "sizes", None):
        return AccessWindow(
            port_index=port_index,
            role=role,  # type: ignore[arg-type]
            tile_id=tile_id,
            byte_start=0,
            byte_end=total_bytes,
            exact=False,
        )
    starts = tuple(int(s) for s in fp.start_indices)
    sizes = tuple(int(s) for s in fp.sizes)
    if len(starts) != len(tensor.shape) or any(s <= 0 for s in sizes):
        return AccessWindow(
            port_index=port_index,
            role=role,  # type: ignore[arg-type]
            tile_id=tile_id,
            byte_start=0,
            byte_end=total_bytes,
            exact=False,
        )
    clamped_sizes = tuple(min(sz, max(0, dim - st)) for st, sz, dim in zip(starts, sizes, tensor.shape))
    if any(sz <= 0 for sz in clamped_sizes):
        return AccessWindow(
            port_index=port_index,
            role=role,  # type: ignore[arg-type]
            tile_id=tile_id,
            byte_start=0,
            byte_end=0,
            exact=True,
            box_offsets=starts,
            box_extents=clamped_sizes,
        )
    strides = tensor.strides if tensor.strides is not None else default_strides(tensor.shape, tensor.layout)
    es = tensor.dtype.element_size
    b0 = sum(st * strd for st, strd in zip(starts, strides)) * es
    b1 = (sum((st + sz - 1) * strd for st, sz, strd in zip(starts, clamped_sizes, strides)) + 1) * es
    return AccessWindow(
        port_index=port_index,
        role=role,  # type: ignore[arg-type]
        tile_id=tile_id,
        byte_start=max(0, b0),
        byte_end=min(total_bytes, max(b0, b1)),
        exact=True,
        box_offsets=starts,
        box_extents=clamped_sizes,
    )


def resolve_with_plugin(
    problem: RegionProblem,
    spec_key: str,
    *,
    op_type: Optional[str] = None,
    inputs: Optional[Sequence[RegionTensor]] = None,
    outputs: Optional[Sequence[RegionTensor]] = None,
    semantic_attrs: Optional[Mapping[str, object]] = None,
    alias_input_idx: Optional[int] = None,
    max_candidates: int = 8,
    intended_block_dim: Optional[int] = None,
):
    """Resolve tiling strictly through the authoritative L1-A tiling plugin and selector."""
    from ..tiling.catalog import get_tiling_spec
    from ..tiling.hardware import fits_hardware
    from ..tiling.selector import candidate_score, generate_candidates
    from ..tiling.types import TilingProblem, TilingRequest, resolve_selection

    spec = get_tiling_spec(spec_key)
    in_list = problem.inputs if inputs is None else tuple(inputs)
    out_list = problem.outputs if outputs is None else tuple(outputs)
    in_metas, out_metas = _make_meta_tensors(in_list, out_list, alias_input_idx=alias_input_idx)
    hw = _target_to_hardware_profile(problem.target)
    budget = problem.target.aic_count if intended_block_dim is None else int(intended_block_dim)

    t_prob = TilingProblem(
        op_type=op_type or problem.op,
        inputs=in_metas,
        outputs=out_metas,
        hardware=hw,
        intended_block_dim=budget,
        semantic_attrs=dict(semantic_attrs) if semantic_attrs is not None else {},
    )

    inner_pins: dict[str, int] = {}
    geom_pins: dict[str, int] = {}
    for k, v in problem.constraints.items():
        if k in ("provider", "moe_affinity", "core_group_budget"):
            continue
        if k in spec.contract.inner_block_fields:
            inner_pins[k] = int(v)
        elif k in spec.contract.tile_geometry_fields:
            geom_pins[k] = int(v)
    t_req = TilingRequest(inner_block=inner_pins, tile_geometry=geom_pins)

    try:
        candidates = list(generate_candidates(spec, t_req, max_candidates, t_prob))
        if not candidates:
            candidates = [spec.baseline(t_prob, t_req)]
    except (ValueError, TypeError) as exc:
        msg = str(exc)
        pred = "ascendc_native_tiler_unavailable" if "ascendc tiling ext" in msg else "tiling_abi"
        return None, UnsupportedRegion(problem.region_id, problem.op, msg, pred)
    except (RuntimeError, OSError) as exc:
        msg = str(exc)
        pred = "ascendc_native_tiler_unavailable" if ("ascendc tiling ext" in msg or "_prebuilt" in msg) else "tiling_runtime"
        return None, UnsupportedRegion(problem.region_id, problem.op, msg, pred)

    best_score = None
    best_resolved = None
    best_est = None
    last_err = ""
    for sel in candidates:
        try:
            est = spec.estimate_resources(t_prob, sel.inner_block)
            # Vendor-owned AscendC C++ tilers (no inner-block search) report conservative ub_bytes
            # without exposing private L1/L0 buffers; enforce all reported capacity bounds without
            # spuriously rejecting vendor AIC/MIX specs for omitted L1/L0 fields.
            if spec_key.startswith("ascendc_") and not spec.contract.inner_block_fields and est.l1_bytes is None:
                from ..tiling.types import ResourceEstimate as _ResEst

                check_est = _ResEst(
                    engine="mix",
                    ub_bytes=est.ub_bytes,
                    l1_bytes=est.l1_bytes,
                    l0a_bytes=est.l0a_bytes,
                    l0b_bytes=est.l0b_bytes,
                    l0c_bytes=est.l0c_bytes,
                )
            else:
                check_est = est
            ok, reason = fits_hardware(hw, check_est)
            if not ok:
                last_err = reason
                continue
            resolved = resolve_selection(spec, t_prob, sel)
            score = (0,) if len(candidates) == 1 else candidate_score(spec, t_prob, sel, resolved.runtime, est)
        except (ValueError, TypeError) as exc:
            last_err = str(exc)
            continue
        except (RuntimeError, OSError) as exc:
            msg = str(exc)
            pred = "ascendc_native_tiler_unavailable" if ("ascendc tiling ext" in msg or "_prebuilt" in msg) else "tiling_runtime"
            return None, UnsupportedRegion(problem.region_id, problem.op, msg, pred)
        if best_score is None or score < best_score:
            best_score = score
            best_resolved = resolved
            best_est = est

    if best_resolved is None or best_est is None:
        pred = "ascendc_native_tiler_unavailable" if "ascendc tiling ext" in last_err else "tiling_abi"
        return None, UnsupportedRegion(
            problem.region_id,
            problem.op,
            last_err or f"no feasible candidate for {spec_key}",
            pred,
        )

    res_fp = ResourceFootprint(
        engine=best_est.engine,  # type: ignore[arg-type]
        ub_bytes=best_est.ub_bytes,
        l1_bytes=best_est.l1_bytes,
        l0a_bytes=best_est.l0a_bytes,
        l0b_bytes=best_est.l0b_bytes,
        l0c_bytes=best_est.l0c_bytes,
    )
    # Only project plugin windows when input/output arity matches problem ports.
    if len(in_metas) == len(problem.inputs) and len(out_metas) == len(problem.outputs):
        windows = _project_plugin_windows(spec, best_resolved, problem, in_metas, out_metas)
    else:
        windows = full_tensor_windows(problem, int(best_resolved.runtime.tilecnt))
    return (best_resolved, windows, res_fp), None
