"""Host-only acceptance checks for the tiling plugin architecture."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType, SimpleNamespace

from triton_dist.mega_kernel_ascend.core.registry import OpIOPolicy, Registry
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    PackedLayout,
    ResourceEstimate,
    RuntimeTiling,
    TileFootprint,
    TilingContract,
    TilingProblem,
    TilingRequest,
    TilingSelection,
    WorkEstimate,
    SelectionRecord,
    SelectionSourceChain,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling import catalog
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops._base import (
    FixedInnerBlockSpec,
    RowTilingSpec,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.add import (
    Elementwise1DSpec,
    ElementwiseRowsSpec,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.add_rms_norm import (
    AddRMSNormSpec,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.plan import PlanEntry
from triton_dist.mega_kernel_ascend.models_blade.tiling.selector import (
    candidate_score,
    estimate_resources,
    generate_candidates,
    resolve_selection,
)


class _Tensor:
    shape = (17,)
    ndim = 1

    def numel(self):
        """Return the fixed test tensor element count."""
        return 17

    def element_size(self):
        """Return the fixed test tensor element size."""
        return 2


@dataclass(frozen=True)
class _FakeSpec:
    key = "fake.elementwise"
    policy_version = "test-v1"
    contract = TilingContract(
        packed_layout=PackedLayout(("N", "TILE_N")),
        inner_block_fields=frozenset({"BLOCK_N"}),
        tile_geometry_fields=frozenset({"TILE_N"}),
    )
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 1})
    default_configs = ()

    def baseline(self, problem, request):
        """Return the fake plugin's default or pinned selection."""
        del problem
        tile_n = int((request.tile_geometry or {}).get("TILE_N", 8))
        return TilingSelection({"BLOCK_N": 4}, {"TILE_N": tile_n})

    def generate_inner_blocks(self, problem, request):
        """Return the fake plugin's single compiled block."""
        del problem, request
        return ({"BLOCK_N": 4},)

    def generate_tile_geometries(self, problem, inner_block, request):
        """Return pinned or built-in fake geometry candidates."""
        del problem, inner_block
        if request.tile_geometry:
            return (request.tile_geometry,)
        return ({"TILE_N": 4}, {"TILE_N": 8})

    def resolve(self, problem, selection):
        """Resolve the fake selection into runtime arguments."""
        n = int(problem.outputs[0].numel())
        tile_n = int(selection.tile_geometry["TILE_N"])
        return RuntimeTiling(
            {"N": n, "TILE_N": tile_n},
            (n + tile_n - 1) // tile_n,
        )

    def estimate_resources(self, problem, inner_block):
        """Estimate the fake plugin's UB requirement."""
        return ResourceEstimate(
            engine="aiv",
            ub_bytes=int(inner_block["BLOCK_N"]) * 2,
            aiv_parallelism_limit=problem.hardware.aiv_count,
        )

    def estimate_work(self, problem, selection, runtime):
        """Estimate padded work for the fake plugin."""
        logical = int(problem.outputs[0].numel())
        executed = runtime.tilecnt * int(selection.tile_geometry["TILE_N"])
        return WorkEstimate(logical, executed, executed, executed - logical)

    def tile_footprint(
        self, resolved, tile_id, tensor, *, role="input", index=0
    ):
        """Return the one-dimensional fake tile footprint."""
        del role, index
        tile_n = int(resolved.tile_geometry["TILE_N"])
        return TileFootprint((int(tile_id) * tile_n,), (tile_n,))


def _problem():
    """Construct a hardware-backed problem for fake-plugin checks."""
    tensor = _Tensor()
    return TilingProblem(
        op_type="fake",
        inputs=(tensor,),
        outputs=(tensor,),
        hardware=HardwareProfile.pinned("950"),
        intended_block_dim=28,
    )


def test_fake_plugin_runs_without_selector_changes():
    """Verify a new plugin can use selector services without selector edits."""
    spec = _FakeSpec()
    problem = _problem()
    candidates = tuple(
        generate_candidates(spec, TilingRequest(), 8, problem))
    assert all(isinstance(item, TilingSelection) for item in candidates)
    assert [dict(item.tile_geometry) for item in candidates] == [
        {"TILE_N": 4}, {"TILE_N": 8},
    ]
    resolved = resolve_selection(spec, problem, candidates[1])
    resources = estimate_resources(spec, problem, resolved.selection)
    work = spec.estimate_work(problem, resolved.selection, resolved.runtime)
    score = candidate_score(
        spec, problem, resolved.selection, resolved.runtime, resources)
    footprint = spec.tile_footprint(
        resolved, 1, problem.outputs[0], role="output", index=0)
    assert resolved.runtime.args == {"N": 17, "TILE_N": 8}
    assert resolved.tilecnt == 3
    assert resources.ub_bytes == 8
    assert work.padding == 7
    assert isinstance(score, tuple)
    assert footprint == TileFootprint((8,), (8,))


def test_catalog_discovers_fake_module_and_rejects_duplicate_keys():
    """Verify deterministic discovery accepts one owner and rejects duplicates."""
    original = catalog.discover_modules
    fake_module = SimpleNamespace(
        __name__="test_plugins.fake",
        TILING_SPECS=(_FakeSpec(),),
    )
    try:
        catalog.discover_modules = lambda: (fake_module,)
        catalog._reset_catalog_for_test()
        assert catalog.get_tiling_spec("fake.elementwise").key == "fake.elementwise"

        duplicate_module = SimpleNamespace(
            __name__="test_plugins.duplicate",
            TILING_SPECS=(_FakeSpec(),),
        )
        catalog.discover_modules = lambda: (fake_module, duplicate_module)
        catalog._reset_catalog_for_test()
        try:
            catalog.tiling_specs()
        except ValueError as exc:
            assert "duplicate tiling spec key" in str(exc)
        else:
            raise AssertionError("duplicate tiling spec key was accepted")
    finally:
        catalog.discover_modules = original
        catalog._reset_catalog_for_test()


def test_registry_rejects_duplicate_op_type():
    """Verify task registration keeps one owner for each op type."""
    registry = Registry()

    def compute():
        """Provide a minimal callable for registry validation."""
        return None

    def codegen(task):
        """Provide a minimal codegen callable for registry validation."""
        return str(task)

    kwargs = dict(
        op_type="fake",
        device_core="aiv",
        compute=compute,
        codegen_func=codegen,
        tiling_spec_key="fake.elementwise",
        io_policy=OpIOPolicy(external=True),
    )
    registry.register_op(**kwargs)
    try:
        registry.register_op(**kwargs)
    except ValueError as exc:
        assert "duplicate blade op registration" in str(exc)
    else:
        raise AssertionError("duplicate op_type was accepted")


def test_builtin_specs_reuse_common_selection_bases():
    """Keep fixed-block and row-window behavior out of individual plugins."""
    assert issubclass(Elementwise1DSpec, FixedInnerBlockSpec)
    assert issubclass(ElementwiseRowsSpec, RowTilingSpec)
    assert issubclass(AddRMSNormSpec, RowTilingSpec)
    for method in (
        "baseline",
        "generate_inner_blocks",
        "generate_tile_geometries",
        "resolve",
        "estimate_work",
        "tile_footprint",
    ):
        assert method not in ElementwiseRowsSpec.__dict__


def test_selection_source_chain_preserves_source_priority():
    """Verify future selection sources can compose without changing plugins."""
    selection = TilingSelection({"BLOCK_N": 4}, {"TILE_N": 8})

    class Source:
        """Return a fixed record while tracking lookup order."""

        def __init__(self, name, result):
            """Store the source identity and optional lookup result."""
            self.name = name
            self.result = result

        def lookup(self, locator, problem, spec):
            """Record this lookup and return the configured result."""
            del locator, problem, spec
            calls.append(self.name)
            return self.result

    calls = []
    record = SelectionRecord(selection, "second", {})
    chain = SelectionSourceChain((Source("first", None), Source("second", record)))
    assert chain.lookup(("fake",), _problem(), _FakeSpec()) is record
    assert calls == ["first", "second"]


def test_plan_entry_records_plugin_and_policy_identity():
    """Keep plan replay tied to the exact plugin policy that chose a selection."""
    entry = PlanEntry(
        op_type="fake",
        occurrence_index=0,
        origin="pinned",
        shape_key="shape",
        tiling_spec_key="fake.elementwise",
        policy_version="test-v1",
        packed_fields=("N", "TILE_N"),
        inner_block={"BLOCK_N": 4},
        tile_geometry={"TILE_N": 8},
    )
    restored = PlanEntry.from_json(entry.to_json(), 0)
    assert restored.tiling_spec_key == "fake.elementwise"
    assert restored.policy_version == "test-v1"
    assert restored.selection() == TilingSelection(
        {"BLOCK_N": 4}, {"TILE_N": 8})


def main():
    """Run architecture checks without requiring pytest collection."""
    tests = (
        test_fake_plugin_runs_without_selector_changes,
        test_catalog_discovers_fake_module_and_rejects_duplicate_keys,
        test_registry_rejects_duplicate_op_type,
        test_builtin_specs_reuse_common_selection_bases,
        test_selection_source_chain_preserves_source_priority,
        test_plan_entry_records_plugin_and_policy_identity,
    )
    for test in tests:
        test()
        print(f"[PASS] {test.__name__}")


if __name__ == "__main__":
    main()
