# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host metadata and ModelBuilder auto-selection checks for indexer RoPE."""
import ast
import struct
import unittest
from pathlib import Path

from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile, TilingOptions, TilingProblem, TilingRequest, TileFootprint,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.indexer_rope import INDEXER_ROPE
from triton_dist.mega_kernel_ascend.models_blade.tiling.selector import (
    candidate_score, fits_hardware, generate_candidates, resolve_request, resolve_selection,
)


class TensorMetadata:
    def __init__(self, shape, dtype="bfloat16", pad=0):
        self.shape, self.dtype = tuple(shape), dtype
        self.ndim = len(shape)
        result, stride = [], 1
        for dim in reversed(shape):
            result.append(stride)
            stride *= dim
        self.strides = list(reversed(result))
        self.strides[0] += pad

    def stride(self):
        return tuple(self.strides)

    def element_size(self):
        return 8 if self.dtype == "int64" else 2

    def numel(self):
        result = 1
        for dim in self.shape:
            result *= dim
        return result


def problem(m=53, qh=3, kh=2, pad=0):
    return TilingProblem(
        op_type="indexer_rope",
        inputs=(TensorMetadata((m,), "int64"), TensorMetadata((m, qh, 128), pad=pad),
                TensorMetadata((m, kh, 128), pad=pad), TensorMetadata((97, 64), pad=pad)),
        outputs=(TensorMetadata((m, qh, 128), pad=2*pad),
                 TensorMetadata((m, kh, 128), pad=3*pad)),
        hardware=HardwareProfile.pinned("950"), intended_block_dim=24,
    )


class IndexerRopeMetadataTests(unittest.TestCase):
    def test_runtime_abi_strides_and_exact_tail_coverage(self):
        for m, qh, kh in ((1, 1, 1), (53, 3, 2), (130, 64, 1)):
            for rows in (1, 3, 8, 256):
                p = problem(m, qh, kh, pad=16)
                r = resolve_request(INDEXER_ROPE, p, TilingRequest(tile_geometry={"TILE_ROWS": rows}))
                self.assertEqual(struct.unpack("<10i", r.packed_args),
                                 (m, qh, kh, qh*128+16, kh*128+16, 80,
                                  qh*128+32, kh*128+48, 97, rows))
                self.assertEqual(r.tilecnt, (m+rows-1)//rows)
                for role, tensors in (("input", p.inputs), ("output", p.outputs)):
                    for index, tensor in enumerate(tensors):
                        seen = []
                        for tile in range(r.tilecnt):
                            f = INDEXER_ROPE.tile_footprint(r, tile, tensor, role=role, index=index)
                            if role == "input" and index == 3:
                                self.assertEqual(f, TileFootprint.whole(tensor))
                                continue
                            start, count = f.start_indices[0], f.sizes[0]
                            # Decode independently as the kernel's clamped token loop.
                            self.assertEqual((start, start+count), (tile*rows, min((tile+1)*rows, m)))
                            self.assertEqual(f.sizes[1:], tensor.shape[1:])
                            seen.extend(range(start, start+count))
                        if not (role == "input" and index == 3):
                            self.assertEqual(seen, list(range(m)))

    def test_candidates_resources_and_work(self):
        p = problem(130, 64, 1)
        candidates = list(generate_candidates(INDEXER_ROPE, TilingRequest(), 32, p))
        self.assertGreater(len(candidates), 1)
        resources = []
        scores = []
        for selection in candidates:
            r = resolve_selection(INDEXER_ROPE, p, selection)
            estimate = INDEXER_ROPE.estimate_resources(p, r.inner_block)
            self.assertTrue(fits_hardware(p.hardware, estimate)[0])
            resources.append(estimate)
            work = INDEXER_ROPE.estimate_work(p, selection, r.runtime)
            self.assertEqual(work.logical_work, 130*65*128)
            self.assertEqual(work.executed_work, work.logical_work)
            self.assertEqual(work.padding, 0)
            self.assertEqual(work.tile_volume, min(130, r.tile_geometry['TILE_ROWS'])*65*128)
            scores.append(candidate_score(INDEXER_ROPE, p, selection, r.runtime, estimate))
        self.assertTrue(all(item == resources[0] for item in resources))
        self.assertEqual(len(sorted(scores)), len(candidates))

    def test_invalid_shapes_dtypes_strides_and_pins(self):
        for mutate in (
            lambda p: setattr(p.inputs[1], "shape", (53, 3, 64)),
            lambda p: setattr(p.inputs[2], "shape", (52, 2, 128)),
            lambda p: setattr(p.inputs[3], "shape", (97, 128)),
            lambda p: setattr(p.outputs[0], "shape", (53, 2, 128)),
            lambda p: setattr(p.inputs[0], "dtype", "int32"),
            lambda p: setattr(p.inputs[1], "dtype", "float16"),
            lambda p: setattr(p.inputs[1], "strides", (384, 1, 3)),
            lambda p: setattr(p.inputs[2], "strides", (1, 128, 1)),
            lambda p: setattr(p.inputs[3], "strides", (64, 2)),
            lambda p: setattr(p.outputs[1], "strides", (2**31, 128, 1)),
        ):
            p = problem()
            mutate(p)
            with self.assertRaises(ValueError):
                resolve_request(INDEXER_ROPE, p, TilingRequest())
        for request in (TilingRequest(inner_block={"BLOCK_N": 64}),
                        TilingRequest(tile_geometry={"TILE_ROWS": 0})):
            with self.assertRaises(ValueError):
                resolve_request(INDEXER_ROPE, problem(), request)
        with self.assertRaises(ValueError):
            resolve_request(INDEXER_ROPE, problem(0), TilingRequest())

    def test_builder_wrapper_validation_without_device(self):
        from types import SimpleNamespace
        root = Path(__file__).resolve().parents[2]
        tree = ast.parse((root/'models_blade/op_builders/td/norm_rope.py').read_text(encoding='utf-8-sig'))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'TDNormRopeBuilderMixin')
        fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'make_indexer_rope')
        # Exercise the real wrapper with metadata/storage doubles, not a copy.
        fn.returns = None
        for arg in (*fn.args.args, *fn.args.kwonlyargs):
            arg.annotation = None
        fake_torch = SimpleNamespace(int64='int64', bfloat16='bfloat16')
        ns = {'torch': fake_torch}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), '<builder>', 'exec'), ns)
        p = problem()
        tensors = [*p.inputs, *p.outputs]
        for i, tensor in enumerate(tensors):
            tensor.device = SimpleNamespace(type='npu', index=0)
            tensor.untyped_storage = lambda i=i: SimpleNamespace(data_ptr=lambda: 1000+i*1000)
        recorder = SimpleNamespace(_register_op=lambda *args, **kwargs: (args, kwargs))
        call = ns['make_indexer_rope']
        args, kwargs = call(recorder, *tensors, TILE_ROWS=3)
        self.assertEqual(args[0], 'indexer_rope')
        self.assertEqual(args[1], [tensors[:4], tensors[4:]])
        self.assertEqual(kwargs['tiling_fields'], {'TILE_ROWS': 3, 'BLOCK_N': None})
        for input_index in range(4):
            output = tensors[4]
            old = output.untyped_storage
            output.untyped_storage = tensors[input_index].untyped_storage
            with self.assertRaisesRegex(ValueError, 'separate output storage'):
                call(recorder, *tensors)
            output.untyped_storage = old
        tensors[5].device = SimpleNamespace(type='npu', index=1)
        with self.assertRaisesRegex(ValueError, 'one device'):
            call(recorder, *tensors)
        for tensor in tensors:
            tensor.device = SimpleNamespace(type='cpu', index=None)
        recorder._register_op = lambda *args, **kwargs: self.fail('CPU addresses registered')
        with self.assertRaisesRegex(ValueError, 'on NPU'):
            call(recorder, *tensors)

    def test_kernel_codegen_and_packed_slots(self):
        root = Path(__file__).resolve().parents[2]
        tree = ast.parse((root/'kernels/norm.py').read_text(encoding="utf-8"))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'indexer_rope_compute')
        self.assertIn('triton.jit', [ast.unparse(d) for d in fn.decorator_list])
        self.assertEqual([a.arg for a in fn.args.args], ['ios', 'args', 'tileid', 'tilecnt', 'BLOCK_N'])
        slots = {}
        for n in ast.walk(fn):
            if not isinstance(n, ast.Assign) or not isinstance(n.targets[0], ast.Name):
                continue
            for call in ast.walk(n.value):
                if isinstance(call, ast.Call) and ast.unparse(call.func) == 'tl.load':
                    arg = call.args[0]
                    if isinstance(arg, ast.BinOp) and ast.unparse(arg.left) == 'ap':
                        slots[n.targets[0].id] = ast.literal_eval(arg.right)
        self.assertEqual(slots, dict(zip(INDEXER_ROPE.contract.packed_layout.fields, range(10))))
        tasks = ast.parse((root/'models_blade/tasks/norm.py').read_text(encoding='utf-8'))
        gen = next(n for n in tasks.body if isinstance(n, ast.FunctionDef) and n.name == 'codegen_indexer_rope')
        # Execute only this real pure string generator; avoid Triton imports.
        namespace = {'OpTask': object}
        exec(compile(ast.Module(body=[gen], type_ignores=[]), '<codegen>', 'exec'), namespace)
        from types import SimpleNamespace
        code = namespace[gen.name](SimpleNamespace(inner_block={'BLOCK_N': 128}))
        call = ast.parse(code).body[0].value
        self.assertEqual([kw.arg for kw in call.keywords], ['BLOCK_N'])
        self.assertEqual(ast.literal_eval(call.keywords[0].value), 128)


class IndexerRopeBuilderTests(unittest.TestCase):
    def test_mixed_shape_and_real_rejects_unproduced_metadata_input(self):
        from types import SimpleNamespace
        import torch
        from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.graph_builder import ShapeTensor

        class Real:
            def __init__(self, shape, dtype):
                self.shape, self.dtype = tuple(shape), dtype
                self.device = torch.device("npu:0")

            def data_ptr(self):
                return 0x2000

            def numel(self):
                result = 1
                for dim in self.shape:
                    result *= dim
                return result

            def is_contiguous(self):
                return True

            def untyped_storage(self):
                return SimpleNamespace(data_ptr=lambda: 0x2000)

        builder = ModelBuilder(auto_declare=False)
        self.addCleanup(builder.finalize)
        position = ShapeTensor((4,), torch.int64)
        query = Real((4, 2, 128), torch.bfloat16)
        key = Real((4, 1, 128), torch.bfloat16)
        cache = Real((257, 64), torch.bfloat16)
        query_out = Real((4, 2, 128), torch.bfloat16)
        key_out = Real((4, 1, 128), torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "external input"):
            builder.make_indexer_rope(position, query, key, cache, query_out, key_out)

    def test_pruned_builder_and_output_alias_rejection(self):
        import torch
        from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
        if not hasattr(torch, 'npu') or not torch.npu.is_available():
            self.skipTest('ModelBuilder registration requires NPU tensors')
        pos = torch.arange(130, dtype=torch.int64, device='npu')
        q = torch.empty((130, 3, 128), dtype=torch.bfloat16, device='npu')
        k = torch.empty((130, 1, 128), dtype=torch.bfloat16, device='npu')
        cache = torch.empty((257, 64), dtype=torch.bfloat16, device='npu')
        qo, ko = torch.empty_like(q), torch.empty_like(k)
        builder = ModelBuilder(tiling_options=TilingOptions(prune=True), hardware=HardwareProfile.pinned('950'))
        try:
            op = builder.make_indexer_rope(pos, q, k, cache, qo, ko)
            report = builder.tiling_report()[op]
            self.assertEqual(report.origin, 'provisional')
            self.assertEqual(report.hardware_source, 'pinned')
            self.assertIsNone(report.fallback_reason)
            self.assertGreater(report.candidate_count, 1)
            with self.assertRaisesRegex(ValueError, 'separate output storage'):
                builder.make_indexer_rope(pos, q, k, cache, q, ko)
            with self.assertRaisesRegex(ValueError, 'int64'):
                builder.make_indexer_rope(pos.int(), q, k, cache, qo, ko)
        finally:
            builder.finalize()


if __name__ == '__main__':
    unittest.main()
