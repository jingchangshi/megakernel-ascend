"""Host-only completeness checks for the Blade tiling framework.

This file exercises every current built-in plugin through the same public
orchestration path, while applying structural catalog checks to future plugins
without creating a central per-op fixture list they must edit.  It intentionally
uses lightweight tensor stand-ins: no device launch is needed to validate
selection roles, runtime derivation, resource facts, packed ABI, footprints,
source composition, or plan persistence.
"""
from __future__ import annotations

import json
import struct
import tempfile
from pathlib import Path

from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    RuntimeTiling,
    SelectionRecord,
    SelectionSourceChain,
    TilingProblem,
    TilingRequest,
    TilingSelection,
    coerce_tiling,
    normalize_request,
    tiling_specs,
    validate_resolved_tiling,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.hardware import (
    fits_hardware,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.add import ADD_ROWS
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.matmul import MATMUL_MN
from triton_dist.mega_kernel_ascend.models_blade.tiling.plan import (
    PlanEntry,
    PlanError,
    PlanSelectionSource,
    build_plan,
    dump_plan,
    load_plan,
    model_structure_signature,
    profile_to_json,
    tensor_shape_key,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.selector import (
    CANDIDATE_SPACE_VERSION,
    RESOURCE_MODEL_VERSION,
    candidate_score,
    estimate_resources,
    generate_candidates,
    resolve_request,
    resolve_selection,
)


_BUILTIN_SPEC_KEYS = frozenset({
    "add.1d",
    "add.rows",
    "add_rms_norm.rows",
    "dynamic_mx_quant.rows",
    "dynamic_mx_quant_3d.experts",
    "equal.1d",
    "index.rows",
    "indexer_rope.rows",
    "matmul.mn.kn",
    "matmul.mn.nk",
    "matmul.mn.nk.fc1",
    "matmul.mn.nk.fc2",
    "matmul.n.kn",
    "matmul_transpose.batched.mn",
    "rms_norm_rope_scatter.rows",
    "rms_norm_dynamic_mxfp8.rows",
    "moe_sort_expertidx.1d",
    "silu_mul_up.rows",
    "zeros_like.rows",
})


class _Tensor:
    """Small tensor surface consumed by tiling plugins and plan shape keys."""

    def __init__(self, shape, element_size=2, dtype="bfloat16", layout="strided"):
        """Store shape and metadata without allocating device or host buffers."""
        self.shape = tuple(int(extent) for extent in shape)
        self.ndim = len(self.shape)
        self._element_size = int(element_size)
        self.dtype = dtype
        self.layout = layout

    def numel(self):
        """Return the product of all dimensions."""
        result = 1
        for extent in self.shape:
            result *= extent
        return result

    def element_size(self):
        """Return the configured scalar width in bytes."""
        return self._element_size


def _assert_raises(error_type, function, *args, contains=None, **kwargs):
    """Call a function and assert a particular failure and optional message."""
    try:
        function(*args, **kwargs)
    except error_type as exc:
        if contains is not None:
            assert contains in str(exc), str(exc)
        return exc
    except Exception as exc:
        raise AssertionError(
            f"expected {error_type.__name__}, got {type(exc).__name__}: {exc}"
        ) from exc
    raise AssertionError(f"expected {error_type.__name__}, but the call succeeded")


def _problem_for(spec):
    """Create a non-aligned shape appropriate for one built-in plugin."""
    hardware = HardwareProfile.pinned("950")
    if spec.key == "matmul_transpose.batched.mn":
        # A is [M, BATCH, K] and C is [M, BATCH, N]: the batch axis sits
        # between the row and column axes, while B stays [BATCH, K, N].
        inputs = (_Tensor((130, 3, 192)), _Tensor((3, 192, 257)))
        outputs = (_Tensor((130, 3, 257)),)
    elif spec.key.startswith("matmul"):
        m, n, k = (32 if spec.key == "matmul.n.kn" else 130), 257, 192
        a = _Tensor((m, k))
        b = (_Tensor((k, n)) if spec.weight_layout == "kn"
             else _Tensor((n, k)))
        inputs, outputs = (a, b), (_Tensor((m, n)),)
    elif spec.key == "equal.1d":
        inputs = (_Tensor((769,), element_size=4, dtype="int32"),)
        outputs = (_Tensor((769,), element_size=1, dtype="int8"),)
        attrs = {"scalar_value": 3, "test_marker": 7}
    elif spec.key == "dynamic_mx_quant.rows":
        inputs = (_Tensor((130, 768)),)
        outputs = (
            _Tensor((130, 768), element_size=1, dtype="float8_e4m3"),
            _Tensor((130, 12, 2), element_size=1, dtype="uint8"),
        )
    elif spec.key == "dynamic_mx_quant_3d.experts":
        inputs = (_Tensor((4, 16, 6144)),)
        outputs = (
            _Tensor((4, 16, 6144), element_size=1, dtype="float8_e4m3"),
            _Tensor((4, 16, 96, 2), element_size=1, dtype="uint8"),
        )
    elif spec.key == "index.rows":
        # INT32 path: x[D, N] with int64 indices[M] writes y and y_before.
        inputs = (
            _Tensor((11, 769), element_size=4, dtype="int32"),
            _Tensor((130,), element_size=8, dtype="int64"),
        )
        outputs = (
            _Tensor((130, 769), element_size=4, dtype="int32"),
            _Tensor((130, 769), element_size=4, dtype="int32"),
        )
    elif spec.key == "indexer_rope.rows":
        inputs = (_Tensor((130,), element_size=8, dtype="int64"),
                  _Tensor((130, 3, 128)), _Tensor((130, 1, 128)),
                  _Tensor((257, 64)))
        outputs = (_Tensor((130, 3, 128)), _Tensor((130, 1, 128)))
    elif spec.key == "add_rms_norm.rows":
        inputs = (
            _Tensor((130, 769)),
            _Tensor((130, 769)),
            _Tensor((769,)),
        )
        outputs = (
            _Tensor((130, 769)),
            _Tensor((130, 769)),
            _Tensor((130, 1), element_size=4, dtype="float32"),
        )
    elif spec.key == "zeros_like.rows":
        # One int32 input that the kernel never loads, one int32 output.
        inputs = (_Tensor((130, 769), element_size=4, dtype="int32"),)
        outputs = (_Tensor((130, 769), element_size=4, dtype="int32"),)
    elif spec.key == "rms_norm_rope_scatter.rows":
        # An fp32 [kv | rope] activation, a bf16 gamma, per-row bf16 sin and
        # cos, and a byte-addressed cache whose row holds kv, rope, and scales.
        inputs = (
            _Tensor((130, 576), element_size=4, dtype="float32"),
            _Tensor((512,)),
            _Tensor((130, 64)),
            _Tensor((130, 64)),
            _Tensor((96, 656), element_size=1, dtype="uint8"),
            _Tensor((130,), element_size=8, dtype="int64"),
        )
        outputs = (_Tensor((96, 656), element_size=1, dtype="uint8"),)
    elif spec.key == "rms_norm_dynamic_mxfp8.rows":
        inputs = (
            _Tensor((130, 769), element_size=4, dtype="float32"),
            _Tensor((769,), element_size=2, dtype="bfloat16"),
        )
        outputs = (
            _Tensor((130, 769), element_size=1, dtype="float8_e4m3"),
            _Tensor((130, 25), element_size=1, dtype="uint8"),
        )
    elif spec.key == "moe_sort_expertidx.1d":
        # int32[tokens, topK] token-major input; n = tokens * topK = 737.
        # The expert space is the fixed tiling constant expertEnd -
        # expertStart = 256: output shapes must match it, never define it.
        tokens, top_k, e = 67, 11, 256
        n = tokens * top_k
        inputs = (_Tensor((tokens, top_k), element_size=4, dtype="int32"),)
        outputs = (
            # ios1 doubles as the AscendC workspace: sorted ids |
            # token-major dst->src row map | expert_total_count, so the
            # buffer holds Align(N,4)*2 + Align(actualExpertNum,4) + 1
            # int32 elements.
            _Tensor((((n + 3) // 4 * 4) * 2 + ((e + 3) // 4 * 4) + 1,),
                    element_size=4, dtype="int32"),
            _Tensor((n,), element_size=4, dtype="int32"),
            _Tensor((e,), element_size=8, dtype="int64"),
            _Tensor((e + 1,), element_size=4, dtype="int32"),
        )
    else:
        inputs = (_Tensor((130, 769)), _Tensor((130, 769)))
        outputs = (_Tensor((130, 769)),)
    return TilingProblem(
        op_type=spec.key,
        inputs=inputs,
        outputs=outputs,
        hardware=hardware,
        intended_block_dim=28,
        semantic_attrs=attrs if spec.key == "equal.1d" else {"test_marker": 7},
    )


def _current_builtin_specs():
    """Return current built-ins without making future plugins edit this test."""
    specs = tiling_specs()
    return tuple((key, specs[key]) for key in sorted(_BUILTIN_SPEC_KEYS))


def _valid_candidates(spec, problem, limit=32):
    """Resolve generated candidates and return the legal subset with diagnostics."""
    candidates = tuple(generate_candidates(spec, TilingRequest(), limit, problem))
    assert candidates, f"{spec.key}: candidate generator returned nothing"
    valid, rejected = [], []
    for selection in candidates:
        try:
            resolved = resolve_selection(spec, problem, selection)
            resolved = validate_resolved_tiling(
                spec.key, spec, resolved, spec.contract)
        except (KeyError, TypeError, ValueError) as exc:
            rejected.append((selection, str(exc)))
        else:
            valid.append(resolved)
    assert valid, f"{spec.key}: every generated candidate was invalid: {rejected}"
    return candidates, valid


def _assert_readonly(mapping, key):
    """Verify a public structured mapping rejects mutation."""
    def mutate():
        """Attempt assignment through the mapping's public interface."""
        mapping[key] = 999

    _assert_raises(TypeError, mutate)


_ENTRY_FORMATS = {"i32": "i", "i64": "q", "u16": "H", "u8": "B"}


def _decode_packed_payload(layout, blob):
    """Independently decode a packed payload through the entry grammar."""
    values = {}
    offset = 0
    for entry in layout.fields:
        if entry.startswith(":"):
            pad = int(entry[4:])
            assert blob[offset:offset + pad] == b"\x00" * pad, entry
            offset += pad
            continue
        name, sep, kind = entry.partition(":")
        code = _ENTRY_FORMATS[kind if sep else "i32"]
        (values[name],) = struct.unpack_from("<" + code, blob, offset)
        offset += struct.calcsize("<" + code)
    assert offset == len(blob)
    return values


def test_catalog_contracts_are_complete_and_versioned():
    """Validate catalog identity, protocol hooks, roles, and runtime ABI bounds."""
    specs = tiling_specs()
    assert _BUILTIN_SPEC_KEYS <= frozenset(specs), sorted(specs)
    assert list(specs) == sorted(specs), "catalog order must be deterministic"
    required_methods = (
        "baseline",
        "generate_inner_blocks",
        "generate_tile_geometries",
        "resolve",
        "estimate_resources",
        "estimate_work",
        "tile_footprint",
    )
    for key, spec in specs.items():
        assert spec.key == key
        assert spec.policy_version
        assert spec.engine in ("aic", "aiv")
        assert isinstance(spec.default_configs, tuple)
        assert spec.contract.fields
        # AscendC entries use precompiled bitcode and runtime tiling, so
        # their contracts legitimately declare no compiled InnerBlock fields.
        assert isinstance(spec.contract.inner_block_fields, frozenset), key
        # Fixed worker schedules need no caller-selectable outer geometry.
        assert isinstance(spec.contract.tile_geometry_fields, frozenset)
        assert not (
            spec.contract.inner_block_fields
            & spec.contract.tile_geometry_fields
        )
        assert 0 < spec.contract.packed_size
        # Layout plugins own their scalar widths (e.g. grouped ops use
        # uint64); validate the actual packed ABI instead of assuming int32.
        layout = spec.contract.packed_layout
        assert layout.names and len(set(layout.names)) == len(layout.names)
        assert len(layout.pack({name: 1 for name in layout.names})) == (
            spec.contract.packed_size)
        for method in required_methods:
            assert callable(getattr(spec, method, None)), f"{key}: missing {method}"


def test_every_builtin_spec_completes_the_full_selection_pipeline():
    """Run every plugin from candidate generation through footprint decoding."""
    for key, spec in _current_builtin_specs():
        problem = _problem_for(spec)
        baseline = validate_resolved_tiling(
            key,
            spec,
            resolve_request(spec, problem, TilingRequest()),
            spec.contract,
        )
        _, valid = _valid_candidates(spec, problem)
        for resolved in (baseline, *valid):
            assert frozenset(resolved.inner_block) == (
                spec.contract.inner_block_fields)
            assert frozenset(resolved.tile_geometry) == (
                spec.contract.tile_geometry_fields)
            assert tuple(resolved.runtime.args) == spec.contract.packed_layout.names
            assert resolved.tilecnt > 0
            if not spec.contract.tile_geometry_fields:
                # Whole-array op: exactly one tile by contract.
                assert resolved.tilecnt == 1
            assert len(resolved.packed_args) == spec.contract.packed_size
            assert _decode_packed_payload(
                spec.contract.packed_layout, resolved.packed_args
            ) == {
                name: int(resolved.runtime.args[name])
                for name in spec.contract.packed_layout.names
            }

            resources = estimate_resources(spec, problem, resolved.selection)
            fits, reason = fits_hardware(problem.hardware, resources)
            assert fits, f"{key}: built-in selection exceeds pinned 950: {reason}"
            assert resources.engine == spec.engine

            work = spec.estimate_work(
                problem, resolved.selection, resolved.runtime)
            assert work.logical_work > 0
            assert work.executed_work >= work.logical_work
            assert work.tile_volume > 0
            assert work.padding >= 0
            score = candidate_score(
                spec, problem, resolved.selection, resolved.runtime, resources)
            assert score == candidate_score(
                spec, problem, resolved.selection, resolved.runtime, resources)

            footprint = spec.tile_footprint(
                resolved, 0, problem.outputs[0], role="output", index=0)
            assert footprint is not None, f"{key}: output footprint unavailable"
            assert len(footprint.start_indices) == problem.outputs[0].ndim
            assert len(footprint.sizes) == problem.outputs[0].ndim
            assert all(size > 0 for size in footprint.sizes)


def test_runtime_derivation_matches_each_contract_family():
    """Lock exact runtime args and tile counts for every geometry family."""
    for key, spec in _current_builtin_specs():
        problem = _problem_for(spec)
        if key == "add.1d":
            request = TilingRequest(tile_geometry={"TILE_N": 512})
            expected_args = {"N": 769, "TILE_N": 512}
            expected_tilecnt = 260  # 130 rows * cdiv(769, 512)
        elif key == "rms_norm_rope_scatter.rows":
            request = TilingRequest(tile_geometry={"TILE_ROWS": 8})
            expected_args = {
                "ROW": 130,
                "RMS_HEAD": 512,
                "ROPE_HEAD": 64,
                "TILE_ROWS": 8,
                "D_TILE": 656,
            }
            # Each row window dispatches a norm tile and a rope tile.
            expected_tilecnt = 34
        elif key in {
            "add.rows",
            "add_rms_norm.rows",
            "rms_norm_dynamic_mxfp8.rows",
            "silu_mul_up.rows",
            "zeros_like.rows",
        }:
            request = TilingRequest(tile_geometry={"TILE_ROWS": 8})
            expected_args = {"M": 130, "N": 769, "TILE_ROWS": 8}
            expected_tilecnt = 17
        elif key == "index.rows":
            request = TilingRequest(tile_geometry={"TILE_ROWS": 8})
            expected_args = {"M": 130, "N": 769, "TILE_ROWS": 8, "D": 11}
            expected_tilecnt = 17
        elif key == "dynamic_mx_quant.rows":
            request = TilingRequest(tile_geometry={"TILE_ROWS": 8})
            expected_args = {"M": 130, "N": 768, "TILE_ROWS": 8}
            expected_tilecnt = 17
        elif key == "dynamic_mx_quant_3d.experts":
            request = TilingRequest(tile_geometry={"TILE_EXPERTS": 2})
            # Row ABI shared with the 2D kernel: rows_total = E*M = 64,
            # TILE_ROWS = TILE_EXPERTS * M = 32.
            expected_args = {"M": 64, "N": 6144, "TILE_ROWS": 32}
            expected_tilecnt = 2
        elif key == "equal.1d":
            request = TilingRequest(tile_geometry={"BLOCK_SIZE": 32})
            expected_args = {
                "SCALAR_VALUE": 3,
                "NUM_ELEMENT": 769,
                "BLOCK_SIZE": 32,
                "NUM_CORE": 25,
            }
            expected_tilecnt = 25
        elif key == "indexer_rope.rows":
            request = TilingRequest(tile_geometry={"TILE_ROWS": 8})
            expected_args = {"M": 130, "QH": 3, "KH": 1, "QS": 384,
                             "KS": 128, "CS": 64, "QOS": 384, "KOS": 128,
                             "P": 257, "TILE_ROWS": 8}
            expected_tilecnt = 17
        elif key == "matmul.n.kn":
            request = TilingRequest(tile_geometry={"TILE_N": 256})
            expected_args = {
                "M": 32,
                "N": 257,
                "K": 192,
                "TILE_M": 32,
                "TILE_N": 256,
                "NUM_TILES_N": 2,
            }
            expected_tilecnt = 2
        elif key == "matmul_transpose.batched.mn":
            request = TilingRequest(
                tile_geometry={"TILE_M": 128, "TILE_N": 256})
            expected_args = {
                "M": 130,
                "N": 257,
                "K": 192,
                "BATCH": 3,
                "TILE_M": 128,
                "TILE_N": 256,
                "NUM_TILES_M": 2,
                "NUM_TILES_N": 2,
            }
            expected_tilecnt = 12  # 3 batches * 2 M tiles * 2 N tiles
        elif key == "moe_sort_expertidx.1d":
            # Whole-array op: no runtime geometry fields exist, so no
            # pins are possible; the packed args carry the AscendC
            # ``n`` / ``k`` / ``expertStart`` / ``expertEnd`` tiling
            # fields (N = flattened tokens*topK = 67*11, TOP_K = 11, v1
            # full-space shard [0, 256)) plus the reserved single-core
            # VBS work split.
            request = TilingRequest()
            expected_args = {
                "N": 737, "TOP_K": 11, "EXPERT_START": 0, "EXPERT_END": 256,
                "VBS_NEED_CORE_NUM": 1, "VBS_PER_CORE_ELEMENTS": 737,
                "VBS_PER_CORE_LOOPS": 1,
                "VBS_PER_CORE_PER_LOOP_ELEMENTS": 737,
                "VBS_PER_CORE_LAST_LOOP_ELEMENTS": 737,
                "VBS_LAST_CORE_ELEMENTS": 737, "VBS_LAST_CORE_LOOPS": 1,
                "VBS_LAST_CORE_PER_LOOP_ELEMENTS": 737,
                "VBS_LAST_CORE_LAST_LOOP_ELEMENTS": 737,
            }
            expected_tilecnt = 1
        else:
            request = TilingRequest(
                tile_geometry={"TILE_M": 128, "TILE_N": 256})
            expected_args = {
                "M": 130,
                "N": 257,
                "K": 192,
                "TILE_M": 128,
                "TILE_N": 256,
                "NUM_TILES_N": 2,
            }
            expected_tilecnt = 4
        resolved = validate_resolved_tiling(
            key,
            spec,
            resolve_request(spec, problem, request),
            spec.contract,
        )
        assert resolved.runtime.args == expected_args, key
        assert resolved.tilecnt == expected_tilecnt, key


def test_geometry_changes_dispatch_but_not_resident_resources():
    """Ensure Geometry remains runtime state while resources depend on InnerBlock."""
    for key, spec in _current_builtin_specs():
        if not spec.contract.tile_geometry_fields:
            # Whole-array plugins schedule exactly one tile with the empty
            # geometry; a second distinct geometry cannot exist by contract
            # (the full-pipeline test above locks tilecnt == 1 instead).
            continue
        problem = _problem_for(spec)
        _, valid = _valid_candidates(spec, problem)
        distinct = []
        seen_geometry = set()
        for resolved in valid:
            geometry_key = tuple(sorted(resolved.tile_geometry.items()))
            if geometry_key not in seen_geometry:
                distinct.append(resolved)
                seen_geometry.add(geometry_key)
            if len(distinct) == 2:
                break
        assert len(distinct) == 2, f"{key}: needs two legal Geometry choices"
        first, second = distinct
        assert first.inner_block == second.inner_block
        assert first.tile_geometry != second.tile_geometry
        assert first.packed_args != second.packed_args
        assert (
            estimate_resources(spec, problem, first.selection)
            == estimate_resources(spec, problem, second.selection)
        )


def test_requests_candidates_and_roles_have_one_canonical_path():
    """Check pins, config aliases, limits, deduplication, and role rejection."""
    row_problem = _problem_for(ADD_ROWS)
    pinned = TilingRequest(tile_geometry={"TILE_ROWS": 8})
    candidates = tuple(generate_candidates(ADD_ROWS, pinned, 32, row_problem))
    assert len(candidates) == 1
    assert candidates[0].tile_geometry == {"TILE_ROWS": 8}
    assert len(tuple(generate_candidates(ADD_ROWS, TilingRequest(), 1,
                                         row_problem))) == 1

    fixed_inner = dict(ADD_ROWS.fixed_inner_block)
    accepted = tuple(generate_candidates(
        ADD_ROWS, TilingRequest(inner_block=fixed_inner), 4, row_problem))
    assert accepted and all(item.inner_block == fixed_inner for item in accepted)
    _assert_raises(
        ValueError,
        generate_candidates,
        ADD_ROWS,
        TilingRequest(inner_block={"BLOCK_M": 64, "BLOCK_N": 256}),
        4,
        row_problem,
        contains="unavailable",
    )

    imported = TilingRequest.from_triton_config(
        {
            "BLOCK_M": 64,
            "BLOCK_N": 128,
            "BLOCK_K": 64,
            "TILE_M": 128,
            "TILE_N": 256,
        },
        MATMUL_MN.contract,
    )
    assert imported.inner_block == {
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 64,
    }
    assert imported.tile_geometry == {"TILE_M": 128, "TILE_N": 256}
    _assert_raises(
        ValueError,
        normalize_request,
        TilingRequest(inner_block={"TILE_M": 128}),
        MATMUL_MN.contract,
        contains="belongs to tile_geometry",
    )
    _assert_raises(
        ValueError,
        normalize_request,
        TilingRequest(tile_geometry={"UNKNOWN": 1}),
        MATMUL_MN.contract,
        contains="has no tiling field",
    )
    _assert_raises(
        ValueError,
        coerce_tiling,
        MATMUL_MN.contract,
        TilingRequest(tile_geometry={"TILE_M": 128}),
        TILE_M=256,
        contains="set both",
    )


def test_structured_state_owns_inputs_and_is_deeply_readonly():
    """Prevent caller mutation and mutable aliases from becoming second sources."""
    inner = {"BLOCK_N": 256}
    geometry = {"TILE_N": 512}
    args = {"N": 769, "TILE_N": 512}
    attrs = {"axis": 1}
    request = TilingRequest(inner_block=inner, tile_geometry=geometry)
    selection = TilingSelection(inner, geometry)
    runtime = RuntimeTiling(args, tilecnt=2)
    problem = TilingProblem(
        "immutable",
        (_Tensor((769,)),),
        (_Tensor((769,)),),
        HardwareProfile.pinned("950"),
        28,
        attrs,
    )
    record = SelectionRecord(
        selection,
        "test",
        {"shape_key": "shape"},
    )
    inner["BLOCK_N"] = 1
    geometry["TILE_N"] = 1
    args["N"] = 1
    attrs["axis"] = 0
    assert request.inner_block["BLOCK_N"] == 256
    assert selection.tile_geometry["TILE_N"] == 512
    assert runtime.args["N"] == 769
    assert problem.semantic_attrs["axis"] == 1
    for mapping, key in (
        (request.inner_block, "BLOCK_N"),
        (selection.tile_geometry, "TILE_N"),
        (runtime.args, "N"),
        (problem.semantic_attrs, "axis"),
        (record.validation_key, "shape_key"),
    ):
        _assert_readonly(mapping, key)


def test_selection_sources_are_ordered_and_preserve_strict_errors():
    """Verify plan/frozen/cache sources can compose without hidden fallbacks."""
    calls = []
    selection = TilingSelection({"BLOCK_N": 256}, {"TILE_N": 512})
    record = SelectionRecord(selection, "frozen", {"shape_key": "shape"})

    class _Source:
        """Configurable source used to observe priority and error propagation."""

        def __init__(self, name, result=None, error=None):
            """Store one lookup outcome."""
            self.name = name
            self.result = result
            self.error = error

        def lookup(self, locator, problem, spec):
            """Record the call, then return or raise the configured outcome."""
            del locator, problem, spec
            calls.append(self.name)
            if self.error is not None:
                raise self.error
            return self.result

    problem = _problem_for(ADD_ROWS)
    chain = SelectionSourceChain((
        _Source("miss"),
        _Source("winner", record),
        _Source("unreached", SelectionRecord(selection, "cache", {})),
    ))
    assert chain.lookup(("add", 0), problem, ADD_ROWS) is record
    assert calls == ["miss", "winner"]

    calls.clear()
    strict = SelectionSourceChain((
        _Source("strict", error=ValueError("invalid frozen artifact")),
        _Source("fallback", record),
    ))
    _assert_raises(
        ValueError,
        strict.lookup,
        ("add", 0),
        problem,
        ADD_ROWS,
        contains="invalid frozen artifact",
    )
    assert calls == ["strict"]


def _sample_plan(problem, resolved):
    """Build one valid plan using current framework version identities."""
    spec = ADD_ROWS
    entry = PlanEntry(
        op_type="add",
        occurrence_index=0,
        origin="pinned",
        shape_key=tensor_shape_key(problem.inputs, problem.outputs),
        tiling_spec_key=spec.key,
        policy_version=spec.policy_version,
        packed_fields=spec.contract.packed_layout.fields,
        inner_block=resolved.inner_block,
        tile_geometry=resolved.tile_geometry,
    )
    return build_plan(
        (entry,),
        model_signature=model_structure_signature((
            (
                "add",
                spec.key,
                spec.policy_version,
                *spec.contract.packed_layout.fields,
            ),
        )),
        hardware=profile_to_json(problem.hardware),
        tiling_versions={
            "candidate_space": CANDIDATE_SPACE_VERSION,
            "resource_model": RESOURCE_MODEL_VERSION,
        },
    )


def test_plan_v5_roundtrip_and_corruption_fail_closed():
    """Check deterministic persistence and reject stale or corrupted plan input."""
    problem = _problem_for(ADD_ROWS)
    resolved = resolve_request(
        ADD_ROWS,
        problem,
        TilingRequest(tile_geometry={"TILE_ROWS": 8}),
    )
    plan = _sample_plan(problem, resolved)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "tiling_plan.json"
        second = Path(directory) / "tiling_plan_second.json"
        dump_plan(plan, str(path))
        dump_plan(plan, str(second))
        assert path.read_bytes() == second.read_bytes()

        loaded = load_plan(str(path), expect_hardware=problem.hardware)
        entry = loaded.entries[0]
        assert entry.tiling_spec_key == ADD_ROWS.key
        assert entry.policy_version == ADD_ROWS.policy_version
        assert entry.packed_fields == ADD_ROWS.contract.packed_layout.fields
        assert entry.selection() == resolved.selection
        source_record = PlanSelectionSource(loaded).lookup(
            entry.locator, problem, ADD_ROWS)
        assert source_record is not None
        assert source_record.selection == resolved.selection
        assert source_record.validation_key["tiling_spec_key"] == ADD_ROWS.key
        assert source_record.validation_key["packed_fields"] == (
            ADD_ROWS.contract.packed_layout.fields)
        _assert_readonly(entry.inner_block, "BLOCK_M")

        raw = json.loads(path.read_text(encoding="utf-8"))
        stale = Path(directory) / "stale.json"
        stale_raw = dict(raw)
        stale_raw["plan_format_version"] = 3
        stale.write_text(json.dumps(stale_raw), encoding="utf-8")
        _assert_raises(
            PlanError, load_plan, str(stale), contains="plan_format_version=3")

        duplicate = Path(directory) / "duplicate.json"
        duplicate_raw = dict(raw)
        duplicate_raw["entries"] = [raw["entries"][0], raw["entries"][0]]
        duplicate.write_text(json.dumps(duplicate_raw), encoding="utf-8")
        _assert_raises(
            PlanError, load_plan, str(duplicate), contains="two entries")

        legacy = Path(directory) / "legacy_identity.json"
        legacy_raw = json.loads(path.read_text(encoding="utf-8"))
        legacy_raw["entries"][0]["strategy"] = "elementwise_rows"
        legacy.write_text(json.dumps(legacy_raw), encoding="utf-8")
        _assert_raises(
            PlanError, load_plan, str(legacy), contains="unsupported fields")

        bad_abi = Path(directory) / "bad_abi.json"
        bad_abi_raw = json.loads(path.read_text(encoding="utf-8"))
        bad_abi_raw["entries"][0]["packed_fields"] = ["M", "M"]
        bad_abi.write_text(json.dumps(bad_abi_raw), encoding="utf-8")
        _assert_raises(
            PlanError, load_plan, str(bad_abi), contains="duplicate names")

        corrupted = Path(directory) / "corrupted_hardware.json"
        corrupted_raw = json.loads(path.read_text(encoding="utf-8"))
        corrupted_raw["hardware"]["ub_bytes"] += 4
        corrupted.write_text(json.dumps(corrupted_raw), encoding="utf-8")
        _assert_raises(
            PlanError, load_plan, str(corrupted), contains="edited by hand")


def main():
    """Run the complete Host-only suite without requiring pytest collection."""
    tests = (
        test_catalog_contracts_are_complete_and_versioned,
        test_every_builtin_spec_completes_the_full_selection_pipeline,
        test_runtime_derivation_matches_each_contract_family,
        test_geometry_changes_dispatch_but_not_resident_resources,
        test_requests_candidates_and_roles_have_one_canonical_path,
        test_structured_state_owns_inputs_and_is_deeply_readonly,
        test_selection_sources_are_ordered_and_preserve_strict_errors,
        test_plan_v5_roundtrip_and_corruption_fail_closed,
        test_detected_hardware_initializes_builder_launch_preferences,
    )
    for test in tests:
        test()
        print(f"[PASS] {test.__name__}")


def test_detected_hardware_initializes_builder_launch_preferences():
    """Constructor-side detection must see the launch preference fields."""
    from unittest.mock import patch
    from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder

    profile = HardwareProfile.pinned("950")
    with patch.object(HardwareProfile, "detect", return_value=profile):
        for intended in (None, 24):
            for mode in (None, "aiv"):
                builder = ModelBuilder(prune=True, intended_block_dim=intended, mix_mode=mode)
                assert builder._hardware is profile
                assert builder._intended_block_dim > 0
                if intended is not None:
                    assert builder._intended_block_dim == intended


if __name__ == "__main__":
    main()
