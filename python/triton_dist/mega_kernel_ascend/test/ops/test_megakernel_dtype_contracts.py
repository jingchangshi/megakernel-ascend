# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_megakernel_dtype_contracts
# CONDITION: ASCEND
"""Host regressions for I64 operands and mixed cache descriptors.

Run this file directly with Python; no Triton, PyTorch or NPU is required.
Load the host tiling modules in an isolated namespace, avoiding the package's
device-runtime imports. TensorMetadata supplies metadata only; these checks do
not execute or simulate the device kernels.
"""

import ast
import importlib
import math
from pathlib import Path
import struct
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
TILING = ROOT / "models_blade/tiling"
PACKAGE = "_megakernel_dtype_test_tiling"


def load_tiling():
    for suffix, path in (("", TILING), (".ops", TILING / "ops")):
        module = ModuleType(PACKAGE + suffix)
        module.__path__ = [str(path)]
        sys.modules[module.__name__] = module
    # types.py only uses torch in postponed type annotations. This placeholder
    # is never used to compute tensor values or to impersonate an NPU runtime.
    with patch.dict(sys.modules, {"torch": ModuleType("torch")}):
        types = importlib.import_module(PACKAGE + ".types")
        specs = [
            importlib.import_module(PACKAGE + ".ops." + name).TILING_SPECS[0]
            for name in ("equal", "index", "rms_norm_rope_scatter")
        ]
    return types, specs


TYPES, (EQUAL, INDEX, SCATTER) = load_tiling()
DTYPES = SimpleNamespace(
    **{
        name: name
        for name in (
            "int8",
            "uint8",
            "int32",
            "int64",
            "bfloat16",
            "float16",
            "float32",
            "float8_e4m3fn",
            "bool",
        )
    }
)


class TensorMetadata:
    sizes = {
        "int8": 1,
        "uint8": 1,
        "int32": 4,
        "int64": 8,
        "bfloat16": 2,
        "float32": 4,
        "float8_e4m3fn": 1,
        "float64": 8,
    }

    def __init__(self, shape, dtype, address=0x1000):
        self.shape, self.dtype, self.address = shape, dtype, address
        self.ndim = len(shape)
        self.device = SimpleNamespace(type="npu", index=0)

    def numel(self):
        return math.prod(self.shape)

    def element_size(self):
        return self.sizes[self.dtype]

    def data_ptr(self):
        return self.address

    def is_contiguous(self):
        return True

    @property
    def nbytes(self):
        return self.numel() * self.element_size()

    def stride(self):
        return tuple(math.prod(self.shape[i + 1 :]) for i in range(self.ndim))


def function(path, name):
    """Compile the actual host wrapper/codegen without importing its runtime."""
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8-sig"))
    node = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name
    )
    for argument in (*node.args.args, *node.args.kwonlyargs):
        argument.annotation = None
    node.returns = None
    namespace = {"torch": DTYPES, "math": math}
    if name == "_assert_no_io_overlap":
        memory_name = "_megakernel_dtype_test_memory"
        if memory_name not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                memory_name, ROOT / "models_blade/memory.py"
            )
            module = importlib.util.module_from_spec(spec)
            sys.modules[memory_name] = module
            spec.loader.exec_module(module)
        namespace["tensors_overlap"] = sys.modules[memory_name].tensors_overlap
    if name == "make_index":
        namespace["_checks"] = SimpleNamespace(
            _assert_no_io_overlap=function(
                "models_blade/op_builders/_checks.py", "_assert_no_io_overlap"
            )
        )
    if name == "make_rms_norm_rope_scatter":
        namespace["_checks"] = SimpleNamespace(
            _assert_same_npu=function(
                "models_blade/op_builders/_checks.py", "_assert_same_npu"
            )
        )
    exec(
        compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace
    )
    return namespace[name]


def resolve(spec, inputs, outputs, geometry, attrs=None):
    problem = TYPES.TilingProblem(
        op_type="test",
        inputs=inputs,
        outputs=outputs,
        semantic_attrs=attrs or {},
        intended_block_dim=24,
        hardware=None,
    )
    selection = TYPES.TilingSelection(spec.fixed_inner_block, geometry)
    runtime = spec.resolve(problem, selection)
    # Exercise the same cost/packing path used by analytical auto tiling.
    spec.estimate_work(problem, selection, runtime)
    spec.estimate_resources(problem, selection.inner_block)
    resolved = TYPES.resolve_selection(spec, problem, selection)
    assert resolved.packed_args == spec.contract.packed_layout.pack(runtime.args)
    return runtime


class DtypeContracts(unittest.TestCase):
    def test_equal_scalar_full_signed_width_and_offsets(self):
        for dtype in ("int32", "int64"):
            for scalar in (-(2**63), -(2**40) - 3, -3, 2**40 + 3, 2**63 - 1):
                x = TensorMetadata((769,), dtype)
                y = TensorMetadata((769,), "int8", 0x10000)
                runtime = resolve(
                    EQUAL, (x,), (y,), {"BLOCK_SIZE": 33}, {"scalar_value": scalar}
                )
                packed = EQUAL.contract.packed_layout.pack(runtime.args)
                self.assertEqual(struct.unpack("<q3i", packed), (scalar, 769, 33, 24))
                self.assertEqual(struct.unpack_from("<i", packed, 8)[0], 769)
                recorder = SimpleNamespace(_register_op=lambda *a, **kw: (a, kw))
                result = function(
                    "models_blade/op_builders/td/elementwise.py", "make_equal_scalar_1d"
                )(recorder, x, y, scalar)
                self.assertEqual(result[1]["extra_params"]["scalar_value"], scalar)

    def test_equal_rejects_scalar_overflow_and_wrong_dtype(self):
        x, y = TensorMetadata((7,), "int64"), TensorMetadata((7,), "int8")
        for scalar in (-(2**63) - 1, 2**63):
            with self.assertRaises(ValueError):
                resolve(EQUAL, (x,), (y,), {"BLOCK_SIZE": 3}, {"scalar_value": scalar})
            with self.assertRaises(ValueError):
                function(
                    "models_blade/op_builders/td/elementwise.py", "make_equal_scalar_1d"
                )(None, x, y, scalar)
        for tensor in (x, y):
            original = tensor.dtype
            tensor.dtype = "float64"
            with self.assertRaises(ValueError):
                resolve(EQUAL, (x,), (y,), {"BLOCK_SIZE": 3}, {"scalar_value": 0})
            tensor.dtype = original

    def test_codegen_preserves_i64_and_output_semantics(self):
        for dtype, count in (("bfloat16", 1), ("int32", 2), ("int64", 1), ("int64", 2)):
            for id_dtype in ("int32", "int64"):
                x = TensorMetadata((7, 513), dtype)
                ids = TensorMetadata((19,), id_dtype, 0x20000)
                outputs = tuple(
                    TensorMetadata((19, 513), dtype, 0x30000 + i * 0x20000)
                    for i in range(count)
                )
                runtime = resolve(INDEX, (x, ids), outputs, {"TILE_ROWS": 5})
                self.assertEqual(runtime.tilecnt, 4)
                task = SimpleNamespace(
                    io_tensors=[(x, ids), outputs],
                    inner_block=INDEX.fixed_inner_block,
                    extra_params={"support_negative": True},
                )
                source = function("models_blade/tasks/index.py", "codegen_index")(task)
                self.assertIn(f"DTYPE=tl.{dtype}, INDEX_DTYPE=tl.{id_dtype}", source)
                self.assertIn(f"ADD_ONE={int(count == 2)}", source)
                recorder = SimpleNamespace(_register_op=lambda *a, **kw: (a, kw))
                result = function(
                    "models_blade/op_builders/td/index_gather_scatter.py", "make_index"
                )(recorder, x, ids, *outputs)
                self.assertEqual(len(result[0][1][1]), count)
        task = SimpleNamespace(
            io_tensors=[(TensorMetadata((7,), "int64"),), ()],
            inner_block={"BLOCK_N": 256},
        )
        self.assertIn(
            "DTYPE=tl.int64",
            function("models_blade/tasks/equal.py", "codegen_equal_scalar_1d")(task),
        )

    def cache_operands(self, dtype="float8_e4m3fn"):
        size = TensorMetadata.sizes[dtype]
        x = TensorMetadata((3, 576), "float32", 0x10000)
        gamma = TensorMetadata((512,), "bfloat16", 0x20000)
        sin = TensorMetadata((3, 64), "bfloat16", 0x30000)
        cos = TensorMetadata((3, 64), "bfloat16", 0x40000)
        cache = TensorMetadata((2, 4, 1, 656 // size), dtype, 0x50000)
        ids = TensorMetadata((3,), "int64", 0x60000)
        # A distinct descriptor over the exact same bytes and packed rows.
        out = TensorMetadata((8, 656), "uint8", cache.address)
        return (x, gamma, sin, cos, cache, ids), out

    def test_cache_storage_descriptors_have_identical_byte_abi(self):
        for dtype in ("uint8", "float8_e4m3fn", "bfloat16", "float32"):
            inputs, out = self.cache_operands(dtype)
            runtime = resolve(SCATTER, inputs, (out,), {"TILE_ROWS": 2})
            self.assertEqual(runtime.args["D_TILE"], 656)
            self.assertEqual(runtime.tilecnt, 4)
            recorder = SimpleNamespace(_register_op=lambda *a, **kw: (a, kw))
            result = function(
                "models_blade/op_builders/td/norm_rope.py", "make_rms_norm_rope_scatter"
            )(recorder, *inputs, out)
            self.assertEqual(result[0][0], "rms_norm_rope_scatter")

    def test_cache_mismatched_aliases_and_pitch_rejected(self):
        for shape, address in (
            ((8, 656), 0x50004),
            ((4, 656), 0x50000),
            ((4, 1312), 0x50000),
        ):
            inputs, _ = self.cache_operands()
            out = TensorMetadata(shape, "uint8", address)
            with self.assertRaises(ValueError):
                resolve(SCATTER, inputs, (out,), {"TILE_ROWS": 2})
            with self.assertRaises(AssertionError):
                function(
                    "models_blade/op_builders/td/norm_rope.py",
                    "make_rms_norm_rope_scatter",
                )(None, *inputs, out)

    def test_equal_abi_version_invalidates_old_plans(self):
        self.assertEqual(EQUAL.policy_version, "v2")
        self.assertEqual(EQUAL.contract.packed_size, 20)

    def test_cache_aliases_share_graph_id_and_preserve_descriptor(self):
        path = ROOT.parent / "mega_triton_kernel/core/op_graph.py"
        spec = importlib.util.spec_from_file_location("_dtype_test_op_graph", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        for dtype, enum in (
            ("float8_e4m3fn", module.DType.FP8_E4M3),
            ("bfloat16", module.DType.BF16),
            ("float32", module.DType.F32),
        ):
            inputs, out = self.cache_operands(dtype)
            node = SimpleNamespace(
                io_tensors=[inputs, (out,)],
                tasks=[],
                op_type="rms_norm_rope_scatter",
                extra_params={"opgraph_omit_attrs": True, "opgraph_omit_deps": True},
            )
            with patch.dict(sys.modules, {"torch": DTYPES}):
                graph = module.build_opgraph_from_graph(SimpleNamespace(_nodes=[node]))
            cache_id = graph.ops[0].inputs[4]
            self.assertEqual(cache_id, graph.ops[0].outputs[0])
            self.assertEqual(graph.tensors[cache_id].desc.dtype, enum)
            restored = module.deserialize_opgraph(module.serialize_opgraph(graph))
            self.assertEqual(restored.ops[0].inputs[4], restored.ops[0].outputs[0])
            self.assertEqual(
                restored.tensors[cache_id].desc.shape, list(inputs[4].shape)
            )


if __name__ == "__main__":
    unittest.main()
