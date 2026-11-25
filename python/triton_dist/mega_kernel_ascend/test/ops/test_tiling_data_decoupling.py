"""Host-only acceptance checks for tiling data decoupling."""

from dataclasses import replace
from types import SimpleNamespace

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tasks.linear import _codegen_matmul
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingProblem,
    TilingRequest,
    TilingSelection,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.types import PackedLayout
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.add import (
    ADD_1D,
    ADD_ROWS,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.add_rms_norm import (
    ADD_RMS_NORM,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.matmul import (
    MATMUL_MN,
    MATMUL_MN_KN_V1,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.matmul_mxfp8 import (
    MATMUL_MXFP8,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.selector import (
    estimate_resources,
    resolve_request,
)


class _Tensor:
    def __init__(self, shape, element_size=2):
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self._element_size = element_size
        self.dtype = (
            torch.float32 if element_size == 4 else torch.bfloat16
        )

    def numel(self):
        result = 1
        for extent in self.shape:
            result *= extent
        return result

    def element_size(self):
        return self._element_size


def _signatures(*resolved):
    builder = ModelBuilder.__new__(ModelBuilder)
    builder._tiling = {index: value for index, value in enumerate(resolved)}
    builder._tiling_specs = {
        index: MATMUL_MN for index in range(len(resolved))
    }
    return builder._tiling_signature(), builder._dispatch_signature()


def _resolve(spec, inputs, outputs, request):
    problem = TilingProblem(
        op_type=spec.key,
        inputs=inputs,
        outputs=outputs,
        hardware=HardwareProfile.pinned("950"),
        intended_block_dim=28,
    )
    return resolve_request(spec, problem, request)


def test_matmul_geometry_does_not_change_compilation_or_resources():
    a, b, out = _Tensor((130, 192)), _Tensor((192, 257)), _Tensor((130, 257))
    tiling_spec = MATMUL_MN
    small = _resolve(tiling_spec,
        [a, b], [out], TilingRequest(tile_geometry={"TILE_M": 64, "TILE_N": 128}))
    large = _resolve(tiling_spec,
        [a, b], [out], TilingRequest(tile_geometry={"TILE_M": 128, "TILE_N": 256}))

    assert small.inner_block == large.inner_block
    assert small.tile_geometry != large.tile_geometry
    assert small.runtime.args != large.runtime.args
    assert small.tilecnt == 9 and large.tilecnt == 4
    assert small.packed_args != large.packed_args

    small_source = _codegen_matmul(
        SimpleNamespace(inner_block=small.inner_block), "matmul_compute")
    large_source = _codegen_matmul(
        SimpleNamespace(inner_block=large.inner_block), "matmul_compute")
    assert small_source == large_source
    small_compile, small_dispatch = _signatures(small)
    large_compile, large_dispatch = _signatures(large)
    assert small_compile == large_compile
    assert small_dispatch != large_dispatch

    problem = TilingProblem(
        "Matmul", [a, b], [out], HardwareProfile.pinned("950"), 28)
    assert (
        estimate_resources(tiling_spec, problem, small.selection)
        == estimate_resources(tiling_spec, problem, large.selection)
    )


def test_mxfp8_nz_tail_work():
    problem = TilingProblem(
        "matmul_mxfp8",
        (
            torch.empty((1, 64), dtype=torch.float8_e4m3fn),
            torch.empty((1, 4, 16, 32), dtype=torch.float8_e4m3fn),
            torch.empty((1, 2), dtype=torch.uint8),
            torch.empty((32, 2), dtype=torch.uint8),
        ),
        (torch.empty((1, 32), dtype=torch.float32),),
        HardwareProfile.pinned("950"), 28,
    )
    request = TilingRequest(tile_geometry={"TILE_M": 256, "TILE_N": 256})
    resolved = resolve_request(MATMUL_MXFP8, problem, request)
    work = MATMUL_MXFP8.estimate_work(problem, resolved.selection, resolved.runtime)
    block = resolved.inner_block
    # The valid M/N window fits one inner block inside the 256x256 outer tile.
    block_work = block["BLOCK_SIZE_M"] * block["BLOCK_SIZE_N"] * block["BLOCK_SIZE_K"]
    assert work.executed_work == work.tile_volume == block_work


def test_dispatch_signature_ignores_abi_padding_fields():
    """ABI alignment bytes are packed zeros, not runtime arguments."""
    builder = ModelBuilder.__new__(ModelBuilder)
    builder._tiling = {
        0: SimpleNamespace(
            tile_geometry={"TILE_ROWS": 1},
            contract=SimpleNamespace(
                packed_layout=PackedLayout(("value", ":pad4")),
            ),
            runtime=SimpleNamespace(args={"value": 7}),
            tilecnt=1,
        ),
    }
    signature = builder._dispatch_signature()
    assert signature[0][1] == (("value", 7),)


def test_inner_block_changes_source_and_compile_signature():
    a, b, out = _Tensor((128, 192)), _Tensor((192, 256)), _Tensor((128, 256))
    base = _resolve(MATMUL_MN,
        [a, b], [out], TilingRequest(tile_geometry={"TILE_M": 128, "TILE_N": 256}))
    changed_inner = dict(base.inner_block)
    changed_inner["BLOCK_SIZE_K"] = 128
    changed = replace(
        base,
        selection=TilingSelection(changed_inner, dict(base.tile_geometry)))
    assert _codegen_matmul(
        SimpleNamespace(inner_block=base.inner_block), "matmul_compute") != _codegen_matmul(
            SimpleNamespace(inner_block=changed.inner_block), "matmul_compute")
    assert _signatures(base)[0] != _signatures(changed)[0]


def test_builder_geometry_changes_tilegraph_without_changing_source():
    a = torch.empty((130, 192), dtype=torch.bfloat16)
    b = torch.empty((192, 257), dtype=torch.bfloat16)
    out_small = torch.empty((130, 257), dtype=torch.bfloat16)
    out_large = torch.empty((130, 257), dtype=torch.bfloat16)

    small = ModelBuilder()
    small.make_matmul(a, b, out_small, TILE_M=64, TILE_N=128)
    large = ModelBuilder()
    large.make_matmul(a, b, out_large, TILE_M=128, TILE_N=256)

    small_source = small._code_generator.generate_code(small._op_table)
    large_source = large._code_generator.generate_code(large._op_table)
    assert small_source == large_source
    assert small._tiling_signature() == large._tiling_signature()
    assert small._dispatch_signature() != large._dispatch_signature()
    assert small.build_tilegraph() != large.build_tilegraph()


def test_fixed_inner_strategies_resolve_geometry():
    vector = _Tensor((128, 768))
    one_d = _resolve(ADD_1D,
        [vector, vector], [vector], TilingRequest(tile_geometry={"TILE_N": 512}))
    rows = _resolve(ADD_ROWS,
        [vector, vector], [vector], TilingRequest(tile_geometry={"TILE_ROWS": 8}))
    norm = _resolve(ADD_RMS_NORM,
        [vector, vector, _Tensor((768,))], [vector, vector, _Tensor((128, 1), 4)],
        TilingRequest(tile_geometry={"TILE_ROWS": 16}))
    assert one_d.inner_block == {"BLOCK_N": 256}
    assert rows.inner_block == {"BLOCK_M": 32, "BLOCK_N": 256}
    assert norm.inner_block == {"BLOCK_M": 32, "BLOCK_N": 128}
    assert one_d.tile_geometry == {"TILE_N": 512}
    assert rows.tile_geometry == {"TILE_ROWS": 8}
    assert norm.tile_geometry == {"TILE_ROWS": 16}


def test_structured_tiling_is_immutable_and_task_shares_inner_block():
    a = torch.empty((64, 64), dtype=torch.bfloat16)
    b = torch.empty((64, 128), dtype=torch.bfloat16)
    out = torch.empty((64, 128), dtype=torch.bfloat16)
    builder = ModelBuilder()
    op_id = builder.make_matmul(a, b, out, TILE_M=64, TILE_N=128)
    resolved = builder.tiling_table()[op_id]

    assert builder._op_table[op_id].inner_block is resolved.inner_block
    for mapping, key in (
        (resolved.inner_block, "BLOCK_SIZE_K"),
        (resolved.tile_geometry, "TILE_M"),
        (resolved.runtime.args, "M"),
    ):
        try:
            mapping[key] = 1
        except TypeError:
            pass
        else:
            raise AssertionError(f"{key} mapping is mutable")


def test_requests_require_canonical_names_and_config_aliases_are_isolated():
    vector = _Tensor((128, 768))
    try:
        _resolve(
            ADD_RMS_NORM,
            [vector, vector, _Tensor((768,))],
            [vector, vector, _Tensor((128, 1), 4)],
            TilingRequest(tile_geometry={"BLOCK_ROWS": 16}),
        )
    except ValueError:
        pass
    else:
        raise AssertionError("legacy BLOCK_ROWS request alias was accepted")

    imported = TilingRequest.from_triton_config(
        {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 64,
         "TILE_M": 256, "TILE_N": 512},
        MATMUL_MN_KN_V1,
    )
    assert imported.inner_block == {
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 64,
    }
    assert imported.tile_geometry == {"TILE_M": 256, "TILE_N": 512}


def main():
    tests = (
        test_matmul_geometry_does_not_change_compilation_or_resources,
        test_mxfp8_nz_tail_work,
        test_dispatch_signature_ignores_abi_padding_fields,
        test_inner_block_changes_source_and_compile_signature,
        test_builder_geometry_changes_tilegraph_without_changing_source,
        test_fixed_inner_strategies_resolve_geometry,
        test_structured_tiling_is_immutable_and_task_shares_inner_block,
        test_requests_require_canonical_names_and_config_aliases_are_isolated,
    )
    for test in tests:
        test()
        print(f"[PASS] {test.__name__}")


if __name__ == "__main__":
    main()
