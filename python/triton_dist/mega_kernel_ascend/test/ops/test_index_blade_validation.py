# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Device-free regression checks for Index's registration and dtype contract."""
import ast
import math
import unittest
from pathlib import Path
from types import SimpleNamespace

from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingProblem, TilingRequest
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.index import INDEX_ROWS
from triton_dist.mega_kernel_ascend.models_blade.tiling.selector import resolve_request


class TensorMetadata:
    """Explicit metadata/address double; never registered with the runtime."""
    def __init__(self, shape, dtype, address):
        self.shape, self.dtype, self.address = shape, dtype, address
        self.ndim = len(shape)
        self.device = SimpleNamespace(type="npu", index=0)

    def numel(self):
        return math.prod(self.shape)

    def element_size(self):
        return {"bfloat16": 2, "float16": 2, "int32": 4, "float32": 4,
                "int64": 8, "float64": 8}[self.dtype]

    def data_ptr(self):
        return self.address

    def is_contiguous(self):
        return True


def tensors(dtype="bfloat16", index_dtype="int32"):
    x = TensorMetadata((2, 1), dtype, 1000)
    ids = TensorMetadata((2,), index_dtype, 2000)
    outputs = [TensorMetadata((2, 1), dtype, 3000)]
    if dtype in ("int32", "int64", "float32"):
        outputs.append(TensorMetadata((2, 1), dtype, 4000))
    return x, ids, outputs


class IndexValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Run the actual wrapper without importing the device runtime.
        root = Path(__file__).resolve().parents[2]
        path = root / "models_blade/op_builders/td/index_gather_scatter.py"
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        builder = next(
            n for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "TDIndexGatherScatterBuilderMixin"
        )
        fn = next(n for n in builder.body if isinstance(n, ast.FunctionDef) and n.name == "make_index")
        fn.returns = None
        for arg in (*fn.args.args, *fn.args.kwonlyargs):
            arg.annotation = None
        checks_path = root / "models_blade/op_builders/_checks.py"
        checks_tree = ast.parse(checks_path.read_text(encoding="utf-8-sig"))
        overlap = next(
            n for n in checks_tree.body
            if isinstance(n, ast.FunctionDef) and n.name == "_assert_no_io_overlap"
        )
        overlap.returns = None
        for arg in (*overlap.args.args, *overlap.args.kwonlyargs):
            arg.annotation = None
        from triton_dist.mega_kernel_ascend.models_blade.memory import tensors_overlap
        checks_ns = {"tensors_overlap": tensors_overlap}
        exec(compile(ast.Module(body=[overlap], type_ignores=[]), str(checks_path), "exec"), checks_ns)
        namespace = {
            "torch": SimpleNamespace(bfloat16="bfloat16", int32="int32", int64="int64"),
            "_checks": SimpleNamespace(_assert_no_io_overlap=checks_ns["_assert_no_io_overlap"]),
        }
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), namespace)
        cls.wrapper = staticmethod(namespace["make_index"])

    def call(self, x, ids, outputs, **kwargs):
        recorder = SimpleNamespace(_register_op=lambda *args, **kw: (args, kw))
        return self.wrapper(recorder, x, ids, *outputs, **kwargs)

    def test_valid_dtype_paths_and_adjacent_output_views(self):
        for dtype in ("bfloat16", "int32", "int64"):
            for index_dtype in ("int32", "int64"):
                x, ids, outputs = tensors(dtype, index_dtype)
                # Adjacent regions in one allocation must remain valid.
                outputs[0].address = x.address + x.numel() * x.element_size()
                if len(outputs) == 2:
                    outputs[1].address = outputs[0].address + outputs[0].numel() * outputs[0].element_size()
                self.assertEqual(self.call(x, ids, outputs)[0][0], "index")
                p = TilingProblem(op_type="index", inputs=(x, ids), outputs=tuple(outputs),
                                  hardware=HardwareProfile.pinned("950"), intended_block_dim=24)
                self.assertEqual(resolve_request(INDEX_ROWS, p, TilingRequest()).runtime.args["M"], 2)

    def test_block_m_restriction_and_multirow_geometry(self):
        x, ids, outputs = tensors()
        problem = TilingProblem(
            op_type="index", inputs=(x, ids), outputs=tuple(outputs),
            hardware=HardwareProfile.pinned("950"), intended_block_dim=24)
        for block_m in (2, 4):
            request = TilingRequest(inner_block={"BLOCK_M": block_m},
                                    tile_geometry={"TILE_ROWS": 4})
            with self.subTest(block_m=block_m):
                with self.assertRaisesRegex(ValueError, f"BLOCK_M={block_m} is unavailable"):
                    resolve_request(INDEX_ROWS, problem, request)
                with self.assertRaisesRegex(ValueError, f"BLOCK_M={block_m} is unavailable"):
                    INDEX_ROWS.generate_inner_blocks(problem, request)
        resolved = resolve_request(
            INDEX_ROWS, problem,
            TilingRequest(inner_block={"BLOCK_M": 1},
                          tile_geometry={"TILE_ROWS": 4}))
        self.assertEqual(resolved.inner_block["BLOCK_M"], 1)
        self.assertEqual(resolved.runtime.args["TILE_ROWS"], 4)
        self.assertEqual(resolved.runtime.tilecnt, 1)

    def test_cpu_rejected_before_registration(self):
        x, ids, outputs = tensors()
        for tensor in (x, ids, *outputs):
            tensor.device = SimpleNamespace(type="cpu", index=None)
        recorder = SimpleNamespace(_register_op=lambda *a, **kw: self.fail("CPU addresses registered"))
        with self.assertRaisesRegex(ValueError, "on NPU"):
            self.wrapper(recorder, x, ids, *outputs)

    def test_input_and_output_overlaps_rejected(self):
        for dtype in ("bfloat16", "int32", "int64"):
            for target in ("x", "indices", "output"):
                if dtype == "bfloat16" and target == "output":
                    continue
                for offset in (0, 2, -2):
                    x, ids, outputs = tensors(dtype)
                    source = {"x": x, "indices": ids, "output": outputs[0]}[target]
                    destination = outputs[-1] if target == "output" else outputs[0]
                    destination.address = source.address + offset
                    with self.subTest(dtype=dtype, target=target, offset=offset):
                        with self.assertRaisesRegex(ValueError, "must not overlap"):
                            self.call(x, ids, outputs, TILE_ROWS=2)

    def test_spec_rejects_same_width_wrong_dtypes(self):
        # These checks also protect the generic make_op path, whose tiling
        # resolution uses this spec without calling make_index.
        for field, dtype in (("x", "float16"), ("all", "float32"),
                             ("indices", "float32"), ("indices", "float64"),
                             ("y", "float16"), ("y_before", "float32")):
            x, ids, outputs = tensors("int32" if field in ("all", "y_before") else "bfloat16")
            if field == "all":
                for tensor in (x, ids, *outputs):
                    tensor.dtype = dtype
            else:
                {"x": x, "indices": ids, "y": outputs[0], "y_before": outputs[-1]}[field].dtype = dtype
            p = TilingProblem(op_type="index", inputs=(x, ids), outputs=tuple(outputs),
                              hardware=HardwareProfile.pinned("950"), intended_block_dim=24)
            with self.subTest(field=field, dtype=dtype):
                with self.assertRaises(ValueError):
                    resolve_request(INDEX_ROWS, p, TilingRequest())


if __name__ == "__main__":
    unittest.main()
