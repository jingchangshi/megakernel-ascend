# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Analytical auto-tiling checks for dynamic_mx_quant (2D and 3D specs).
#
# Counterpart of test_dynamic_mx_quant_blade.py: same golden, but the tiling
# decision is produced by the analytical search (prune=True, no TILE_* pin)
# and every layer is validated against invariants instead of a pinned winner.
#
# Host-only part: candidate space, packed ABI, resource fit, work invariants,
# and footprint/tile-id decode equivalence for both tiling specs.
# Device part: full megakernel build with the auto decision + bit-exact run.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_dynamic_mx_quant_blade_auto

import argparse
import os
import struct

import torch
import torch_npu  # noqa: F401
from triton import cdiv

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingOptions,
    TilingProblem,
    TilingRequest,
    tiling_specs,
    validate_resolved_tiling,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.hardware import (
    fits_hardware,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.selector import (
    candidate_score,
    estimate_resources,
    generate_candidates,
    resolve_request,
    resolve_selection,
)
from triton_dist.mega_kernel_ascend.test.ops.test_dynamic_mx_quant_blade import (
    CASES,
    golden_dynamic_mx_quant,
)

HARDWARE = "950"
INTENDED_BLOCK_DIM = 28

# Host-only problems (small enough to keep candidate iteration readable).
HOST_2D = (130, 768)      # M not row-tile aligned; N % 256 == 0
HOST_3D = (4, 16, 6144)   # coarse expert tiling

# Shape and expected codegen window (zero for partial or expert windows).
DEVICE_CASES = {
    "n2048": (CASES["n2048"], 0),
    "prefill": ((120, 6144), 5),
    "partial_window": ((120, 12288), 5),
    "row_windows": ((120, 16384), 5),
    "column_windows": ((24, 32768), 0),
    "e3d": (CASES["e3d"], 0),
}


class _Tensor:
    """Minimal tensor surface consumed by tiling plugins (host-only)."""

    def __init__(self, shape, element_size=2, dtype="bfloat16"):
        self.shape = tuple(int(extent) for extent in shape)
        self.ndim = len(self.shape)
        self._element_size = int(element_size)
        self.dtype = dtype

    def numel(self):
        result = 1
        for extent in self.shape:
            result *= extent
        return result

    def element_size(self):
        return self._element_size


def _problem(spec_key, x_shape, intended_block_dim=INTENDED_BLOCK_DIM):
    """Build a TilingProblem matching the make_<op> signatures."""
    hardware = HardwareProfile.pinned(HARDWARE)
    k = x_shape[-1]
    s_dim = (k + 63) // 64
    inputs = (_Tensor(x_shape, element_size=2, dtype="bfloat16"),)
    if spec_key == "dynamic_mx_quant.rows":
        rows = 1
        for ext in x_shape[:-1]:
            rows *= ext
        outputs = (
            _Tensor((rows, k), element_size=1, dtype="float8_e4m3"),
            _Tensor((rows, s_dim, 2), element_size=1, dtype="uint8"),
        )
    else:
        outputs = (
            _Tensor(x_shape, element_size=1, dtype="float8_e4m3"),
            _Tensor((*x_shape[:-1], s_dim, 2), element_size=1, dtype="uint8"),
        )
    return TilingProblem(
        op_type=spec_key,
        inputs=inputs,
        outputs=outputs,
        hardware=hardware,
        intended_block_dim=intended_block_dim,
    )


def _rows_of(x_shape, spec_key):
    if spec_key == "dynamic_mx_quant.rows":
        rows = 1
        for ext in x_shape[:-1]:
            rows *= ext
        return rows
    return x_shape[0]  # coarse tiles: one per TILE_EXPERTS experts


def check_spec_analytical(spec_key, x_shape):
    """Candidate-space invariants, ABI, resources, work, footprint decode."""
    spec = tiling_specs()[spec_key]
    problem = _problem(spec_key, x_shape)
    rows_total = _rows_of(x_shape, spec_key)

    # Baseline resolves and matches the packed ABI.
    baseline = validate_resolved_tiling(
        spec_key,
        spec,
        resolve_request(spec, problem, TilingRequest()),
        spec.contract,
    )
    assert tuple(baseline.runtime.args) == spec.contract.packed_layout.fields
    unpacked = struct.unpack(
        "<" + "i" * len(spec.contract.packed_layout.fields),
        baseline.packed_args,
    )
    assert unpacked == tuple(
        int(baseline.runtime.args[name])
        for name in spec.contract.packed_layout.fields
    )

    expected_width = 8192 if spec_key == "dynamic_mx_quant.rows" else 32768
    assert dict(baseline.inner_block) == {"BLOCK_M": 8, "BLOCK_N": expected_width // 8}
    pinned = resolve_request(
        spec, problem, TilingRequest(inner_block={"BLOCK_M": 8, "BLOCK_N": 256}))
    assert dict(pinned.inner_block) == {"BLOCK_M": 8, "BLOCK_N": 256}
    assert pinned.packed_args == baseline.packed_args
    try:
        resolve_request(spec, problem, TilingRequest(inner_block={"BLOCK_M": 4}))
    except ValueError as exc:
        assert "BLOCK_M" in str(exc), exc
    else:
        raise AssertionError(f"{spec_key} accepted BLOCK_M=4")

    # Row windows follow AscendC. Expert windows still explore multiple sizes.
    candidates = tuple(generate_candidates(spec, TilingRequest(), 32, problem))
    assert candidates, f"{spec_key}: no candidates"
    geometries = tuple(
        dict(selection.tile_geometry) for selection in candidates)
    assert len(geometries) == len(set(
        tuple(sorted(g.items())) for g in geometries)), (
        f"{spec_key}: duplicate candidates {geometries}")
    if spec_key == "dynamic_mx_quant.rows":
        assert geometries == (dict(baseline.tile_geometry),)
    else:
        assert len(geometries) > 1, f"{spec_key}: search space collapsed"

    valid, rejected = [], []
    for selection in candidates:
        try:
            resolved = resolve_selection(spec, problem, selection)
            resolved = validate_resolved_tiling(
                spec_key, spec, resolved, spec.contract)
        except (KeyError, TypeError, ValueError) as exc:
            rejected.append((selection, str(exc)))
            continue

        # Geometry can vary within an unpinned search with one compiled width.
        assert dict(resolved.inner_block) == dict(baseline.inner_block)
        tile_key = next(iter(spec.contract.tile_geometry_fields))
        tile_val = int(resolved.tile_geometry[tile_key])
        assert tile_val > 0
        assert resolved.tilecnt == cdiv(rows_total, tile_val), (
            f"{spec_key}: tilecnt {resolved.tilecnt} != cdiv("
            f"{rows_total}, {tile_val})")
        assert (resolved.tilecnt - 1) * tile_val < rows_total, (
            f"{spec_key}: last tile is empty")

        # Resources must fit the pinned profile for every candidate.
        resources = estimate_resources(spec, problem, resolved.selection)
        assert resources.engine == spec.engine
        fits, reason = fits_hardware(problem.hardware, resources)
        assert fits, f"{spec_key}: candidate {tile_val} exceeds 950: {reason}"

        # Work model invariants and deterministic scoring.
        work = spec.estimate_work(
            problem, resolved.selection, resolved.runtime)
        assert work.logical_work > 0
        assert work.executed_work >= work.logical_work
        assert work.padding >= 0
        assert work.tile_volume > 0
        score = candidate_score(
            spec, problem, resolved.selection, resolved.runtime, resources)
        assert score == candidate_score(
            spec, problem, resolved.selection, resolved.runtime, resources)
        valid.append((tile_val, resolved))

    assert valid, f"{spec_key}: every candidate rejected: {rejected}"
    print(f"[HOST] {spec_key}: {len(candidates)} candidates, "
          f"{len(rejected)} rejected, "
          f"geometry={sorted(tile for tile, _ in valid)}")

    # Footprint decode must match the kernel's tile-id decode. Use the first
    # candidate's resolved tiling and walk every tile plus one out-of-range id.
    _, resolved = valid[0]
    covered = 0
    for tile_id in range(resolved.tilecnt + 1):
        fp = spec.tile_footprint(
            resolved, tile_id, problem.outputs[0], role="output", index=0)
        if spec_key == "dynamic_mx_quant.rows":
            rows = int(resolved.runtime.args["TILE_ROWS"])
            if tile_id >= resolved.tilecnt:
                assert fp is None, f"{spec_key}: tile {tile_id} out of range"
                continue
            assert fp is not None
            assert fp.start_indices == (tile_id * rows, 0)
            assert fp.sizes[0] == min(rows, rows_total - tile_id * rows), (
                f"{spec_key}: last-tile footprint not clamped to M")
            covered += fp.sizes[0]
        else:
            tile_experts = int(resolved.tile_geometry["TILE_EXPERTS"])
            if tile_id >= resolved.tilecnt:
                assert fp is None, f"{spec_key}: tile {tile_id} out of range"
                continue
            assert fp is not None
            assert fp.start_indices[0] == tile_id * tile_experts, (
                f"{spec_key}: expert window not coarse-aligned")
            assert fp.sizes[0] == min(
                tile_experts, x_shape[0] - tile_id * tile_experts)
            covered += fp.sizes[0]
    assert covered >= rows_total, f"{spec_key}: footprints miss rows"

    # The baseline must appear in the candidate set (deduplicated to one).
    base_tile = baseline.tile_geometry[
        next(iter(spec.contract.tile_geometry_fields))]
    assert any(tile == base_tile for tile, _ in valid)


def check_row_windows():
    spec = tiling_specs()["dynamic_mx_quant.rows"]
    for width in (24, 28, 32):
        for rows, tile_rows, tasks in (
            (8, 1, 8), (23, 1, 23), (24, 1, 24), (25, 2, 13),
            (119, 5, 24), (120, 5, 24), (121, 6, 21),
        ):
            problem = _problem(spec.key, (rows, 6144), width)
            selection, = generate_candidates(spec, TilingRequest(), 8, problem)
            resolved = resolve_selection(spec, problem, selection)
            assert resolved.runtime.args["TILE_ROWS"] == tile_rows
            assert resolved.tilecnt == tasks

    problem = _problem(spec.key, (120, 6144), 32)
    pin = TilingRequest(tile_geometry={"TILE_ROWS": 4})
    selection, = generate_candidates(spec, pin, 8, problem)
    resolved = resolve_selection(spec, problem, selection)
    assert resolved.runtime.args["TILE_ROWS"] == 4
    assert resolved.tilecnt == 30


def check_device_auto(case, device_id=0):
    """Builder with prune=True, unpinned tiling, auto decision asserted."""
    shape, window_rows = DEVICE_CASES[case]
    k = shape[-1]
    rows = 1
    for ext in shape[:-1]:
        rows *= ext
    is_3d = len(shape) == 3
    s_dim = (k + 63) // 64

    os.environ["TRITON_MEGAKERNEL"] = "1"
    torch.npu.set_device(device_id)
    torch.manual_seed(0)
    device = f"npu:{device_id}"

    x_cpu = torch.randn(*shape).to(torch.bfloat16)
    if case in ("partial_window", "row_windows"):
        # Exercise every UB window, including the last short one.
        x_cpu[:, :32] = 0
        x_cpu[:, 32] = torch.nan
        x_cpu[:, 64] = torch.inf
        x_cpu[:, -32:] = torch.finfo(torch.bfloat16).max
    x = x_cpu.to(device)
    y = torch.empty(*shape, dtype=torch.float8_e4m3fn, device=device)
    y.view(torch.uint8).fill_(0xFF)
    if is_3d:
        e, m, _ = shape
        scale = torch.zeros(e, m, s_dim, 2, dtype=torch.uint8, device=device)
    else:
        scale = torch.zeros(rows, s_dim, 2, dtype=torch.uint8, device=device)

    builder = ModelBuilder(
        tiling_options=TilingOptions(prune=True),
        hardware=HardwareProfile.pinned(HARDWARE),
    )
    try:
        if is_3d:
            op_id = builder.make_dynamic_mx_quant_3d(x, y, scale)
        else:
            op_id = builder.make_dynamic_mx_quant(
                x.view(rows, k), y.view(rows, k), scale)
        resolved = builder.tiling_table()[op_id]
        decision = builder.tiling_report()[op_id]

        # Auto decision invariants (no pinned winner).
        assert decision.origin == "provisional", decision.origin
        if is_3d:
            assert decision.candidate_count > 1, decision.candidate_count
        else:
            assert decision.candidate_count == 1, decision.candidate_count
        assert decision.rationale
        assert decision.hardware_source == "pinned", decision.hardware_source

        # Codegen derives from the resolved selection, not a hard-coded one.
        bm = resolved.inner_block["BLOCK_M"]
        bn = resolved.inner_block["BLOCK_N"]
        src, op_src = compile_exported(builder)
        expected_call = (
            "dynamic_mx_quant_rows_compute(ios, args, tileid, tilecnt, "
            f"BLOCK_M={bm}, BLOCK_N={bn}, COLS={k}, WINDOW_ROWS={window_rows})")
        assert expected_call in op_src, op_src
        assert "if dispatch_type == 0:" in src

        # Geometry covers the whole shape.
        if is_3d:
            tile_key = "TILE_EXPERTS"
            span = shape[0]
        else:
            tile_key = "TILE_ROWS"
            span = rows
        tile_val = int(resolved.tile_geometry[tile_key])
        if window_rows:
            assert tile_val == window_rows
        assert resolved.tilecnt == cdiv(span, tile_val)
        assert (resolved.tilecnt - 1) * tile_val < span
        print(f"[AUTO] {case}: {decision.candidate_count} candidates -> "
              f"{tile_key}={tile_val}, tilecnt={resolved.tilecnt}")

        torch.npu.synchronize()
        builder.run(device_id=device_id)

        # Bit-exact against the shared manual golden.
        y_got = y.cpu().view(rows, k)
        scale_got = scale.cpu().view(rows, s_dim * 2)
        y_ref, scale_ref = golden_dynamic_mx_quant(x_cpu.view(rows, k))
        # Invalid groups use the kernel's canonical positive E4M3FN NaN.
        expected = y_ref.view(torch.uint8)
        expected[(expected & 0x7f) == 0x7f] = 0x7f
        assert torch.equal(y_got.view(torch.uint8), expected), f"{case}: y mismatch"
        assert torch.equal(scale_got, scale_ref), f"{case}: scale mismatch"
        print(f"[PASS] {case}: auto tiling bit-exact")
    finally:
        builder.finalize()


def check_chunk_boundaries():
    spec = tiling_specs()["dynamic_mx_quant.rows"]
    for cols, expected_width, expected_processed in (
        (2048, 2048, 2048),
        (2050, 4096, 2560),
        (31488, 32768, 31744),
        (31489, 32768, 31744),
        (32769, 32768, 33280),
    ):
        problem = _problem(spec.key, (1, cols))
        resolved = resolve_request(spec, problem, TilingRequest())
        block = resolved.inner_block
        assert block["BLOCK_M"] * block["BLOCK_N"] == expected_width
        work = spec.estimate_work(problem, resolved.selection, resolved.runtime)
        assert work.executed_work == 2 * expected_processed, (cols, work)
    print("[HOST] dynamic_mx_quant.rows: compiled width and UB chunk boundaries")


def main():
    parser = argparse.ArgumentParser(description="Check Dynamic MX Quant auto tiling.")
    parser.add_argument("--host-only", action="store_true")
    parser.add_argument("--device", type=int, default=0)
    options = parser.parse_args()

    check_spec_analytical("dynamic_mx_quant.rows", HOST_2D)
    check_spec_analytical("dynamic_mx_quant_3d.experts", HOST_3D)
    check_row_windows()
    check_chunk_boundaries()
    if not options.host_only:
        for case in DEVICE_CASES:
            check_device_auto(case, options.device)


if __name__ == "__main__":
    main()
