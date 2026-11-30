# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_ascendc_codegen_bindings
# CONDITION: ASCEND

"""Resolve each emitted AscendC call through the generated module's imports."""
from unittest.mock import Mock, patch

from triton_dist.mega_kernel_ascend import kernels
from triton_dist.mega_kernel_ascend.core.registry import registry
from triton_dist.mega_kernel_ascend.core.task_base import OpTask
from triton_dist.mega_kernel_ascend.models_blade.tasks import ascendc  # noqa: F401


def test_ascendc_codegen_bindings():
    op_types = [op for op in registry.supported_ops() if op.startswith(("ascendc_", "planned_ascendc_"))]
    assert op_types, "no AscendC tasks were registered"
    for op_type in op_types:
        task = OpTask(0, op_type, [[], []], {}, {})
        source = registry.get_codegen(op_type)(task)
        compute = registry.get_compute(op_type)
        call = Mock()
        namespace = {name: getattr(kernels, name) for name in kernels.__all__}
        namespace.update(ios=object(), args=object(), tileid=3, tilecnt=7)
        # Only replace the device boundary. The emitted source must resolve
        # its callable using exactly the imports available to a megakernel.
        with patch.object(kernels.ascendc, compute.__name__, call):
            exec(source, namespace)
        call.assert_called_once_with(namespace["ios"], namespace["args"], 3, 7)


def test_python_extern_bindings():
    """Python bindings fix metadata while preserving each scalar extern ABI."""
    import ast
    from types import SimpleNamespace

    from triton._C import libtriton
    from triton.language.semantic import TritonSemantic
    from triton_dist.mega_kernel_ascend.kernels.ascendc import device
    from triton_dist.mega_kernel_ascend.core.code_generator import make_mega_kernel_src

    context = libtriton.ir.context()
    libtriton.ir.load_dialects(context)
    libtriton.distributed.ir.load_dialects(context)
    builder = libtriton.distributed.ir.DistributedOpBuilder(context)
    builder.set_loc(__file__, 1, 0)
    module = builder.create_module()
    function = builder.get_or_insert_function(
        module, "python_extern_bindings", builder.get_function_ty([], []), "public", False)
    module.push_back(function)
    builder.set_insertion_point_to_start(function.add_entry_block())
    semantic = TritonSemantic(builder)
    tile_args = (1 << 32, 1 << 32, 0, 1)
    with patch.object(device.al, "custom_semantic") as native:
        device.add(*tile_args, _semantic=semantic)
    assert native.call_args.args[0] == "dtile_ascendc_add"
    assert len(native.call_args.args[1:]) == 4
    cases = [
        (device.bind_fusion("td_mk_fused_cube_probe", "cube"), "td_mk_fused_cube_probe", "cube", tile_args),
        (device.bind_fusion("td_mk_fused_vector_probe", "vector"), "td_mk_fused_vector_probe", "vector", tile_args),
        (device.fusion_wait, "td_mk_fusion_wait_v1", "cube_and_vector", (1 << 32, 0)),
        (device.fusion_notify, "td_mk_fusion_notify_v1", "cube_and_vector", (1 << 32, 0)),
        (device.planned_all_reduce, "td_mk_all_reduce_v4", "vector", tile_args),
        (device.planned_all_gather, "td_mk_all_gather_v4", "vector", tile_args),
        (device.planned_allreduce_tiles, "td_mk_allreduce_tiles_v4", "vector", tile_args + (0, 2)),
        (device.planned_allgather_rows, "td_mk_allgather_rows_v4", "vector", tile_args + (0, 2, 2)),
    ]
    for binding, _, _, args in cases:
        binding(*args, _semantic=semantic)
    builder.ret([])
    assert module.verify(), module.str()
    actual = []

    def collect(op):
        if op.get_name() == "distributed.extern_call":
            actual.append((op.get_str_attr("symbol"), op.get_str_attr("distributed.core_type")))

    module.walk(collect)
    assert actual == [(symbol, placement) for _, symbol, placement, _ in cases], module.str()

    source = make_mega_kernel_src({0: SimpleNamespace(fusion=object(), dispatch_type=0)},
                                  {0: ("td_mk_fused_cube_probe", "cube")})
    tree = ast.parse(source)
    assignment = next(n for n in tree.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == "_td_mk_fused_cube_probe"
                              for t in n.targets))
    assert ast.literal_eval(assignment.value.args[0]) == "td_mk_fused_cube_probe"
    kernel = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "kernel")
    invocation = next(n for n in ast.walk(kernel) if isinstance(n, ast.Call)
                      and isinstance(n.func, ast.Name) and n.func.id == "_td_mk_fused_cube_probe")
    assert len(invocation.args) == 4  # Symbol/placement never cross the JIT call boundary.


def main():
    """Run the checks through testFramework's direct Python entry point."""
    test_ascendc_codegen_bindings()
    test_python_extern_bindings()
    print("[PASS] test_ascendc_codegen_bindings")


if __name__ == "__main__":
    main()
