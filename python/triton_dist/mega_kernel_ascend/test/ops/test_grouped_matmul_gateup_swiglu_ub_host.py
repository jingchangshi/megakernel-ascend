# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""CPU validation of the separate UB gate/up planner and native argument ABI."""
import struct
import unittest

import torch

from triton_dist.mega_kernel_ascend.models_blade.tiling.types import TilingProblem, TilingRequest
from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.grouped_matmul_gateup_swiglu_ub_w4a8 import (
    GroupedMatmulGateupSwigluUbW4A8Spec,
)


def problem(n=512, k=320, m=19, **attrs):
    g = 4
    inputs = [torch.empty(m, k, dtype=torch.float8_e4m3fn),
              torch.empty(g, k // 32, n // 16, 16, 16, dtype=torch.uint8),
              torch.empty(g, dtype=torch.int64),
              torch.empty(m, k // 64, 2, dtype=torch.uint8),
              torch.empty(g, n, k // 64, 2, dtype=torch.uint8),
              torch.empty(g + 1, dtype=torch.int32), torch.empty(g, dtype=torch.int64)]
    outputs = [torch.empty(m, n, dtype=torch.bfloat16),
               torch.empty(m, n // 2, dtype=torch.float8_e4m3fn),
               torch.empty(m, n // 128, 2, dtype=torch.uint8),
               torch.empty(m, n // 2, dtype=torch.bfloat16), torch.empty(g, dtype=torch.int64)]
    return TilingProblem("grouped_matmul_gateup_swiglu_ub_w4a8", inputs, outputs, None, 32, attrs)


class GateupUbPlannerTests(unittest.TestCase):
    def setUp(self):
        self.spec = GroupedMatmulGateupSwigluUbW4A8Spec()

    def resolve(self, p):
        selection = self.spec.baseline(p, TilingRequest())
        return selection, self.spec.resolve(p, selection)

    def test_native_abi_and_tile_variants(self):
        for bn in (128, 256):
            for depth in (1, 2):
                p = problem(fused_tile_n=bn, pipeline_depth=depth, dump_intermediates=True)
                selection, runtime = self.resolve(p)
                packed = self.spec.contract.packed_layout.pack(runtime.args)
                self.assertEqual(len(packed), 80)
                fields = struct.unpack("<8qfII4x", packed)
                self.assertEqual(fields[:4], (19, 512, 320, 4))
                self.assertEqual(fields[4], min(32, 19 * ((256 + 255) // 256)))
                self.assertEqual(fields[7:], (1, 1.0, depth, bn))
                self.assertEqual(selection.inner_block["BLOCK_SIZE_K"], 64)
                resources = self.spec.estimate_resources(p, selection.inner_block)
                self.assertLessEqual(resources.ub_bytes, 240 * 1024)
                self.assertLessEqual(resources.l0c_bytes, 128 * 1024)

    def test_glm52_tp8_worker_counts_and_panel_limits(self):
        for m, workers, block_m in ((960, 32, 64), (8, 8, 16), (64, 32, 16), (72, 32, 16)):
            with self.subTest(m=m):
                p = problem(m=m, n=512, k=6144)
                selection, runtime = self.resolve(p)
                self.assertEqual(runtime.tilecnt, workers)
                self.assertEqual(runtime.args["pipelineDepth"], 1 if block_m == 64 else 2)
                self.assertEqual(selection.inner_block["BLOCK_SIZE_M"], block_m)
                self.assertEqual(selection.inner_block["BLOCK_SIZE_N"], 256)
                self.assertEqual(selection.inner_block["BLOCK_SIZE_K"], 192)
                resources = self.spec.estimate_resources(p, selection.inner_block)
                if block_m == 64:
                    self.assertEqual(resources.ub_bytes, 205056)
                    self.assertEqual(resources.l0c_bytes, 131072)
                a_k = 6144 if block_m == 16 else 768
                self.assertEqual(resources.l1_bytes, (512 * 768 + block_m * a_k) * 33 // 32)
                self.assertLessEqual(resources.ub_bytes, 240 * 1024)
                self.assertLessEqual(resources.l1_bytes, 512 * 1024)
                self.assertLessEqual(resources.l0c_bytes, 128 * 1024)

    def test_scale_cache_is_limited_to_glm_short_shapes(self):
        from types import SimpleNamespace
        from triton_dist.mega_kernel_ascend.models_blade.tasks.grouped_matmul_gateup_swiglu_ub_w4a8 import (
            codegen_grouped_matmul_gateup_swiglu_ub_w4a8,
        )
        for m, expected in ((8, True), (64, True), (72, True), (16, False), (120, False), (960, False)):
            with self.subTest(m=m):
                p = problem(m=m, k=6144)
                selection, _ = self.resolve(p)
                task = SimpleNamespace(io_tensors=(p.inputs, p.outputs), inner_block=selection.inner_block)
                self.assertIn(f"UB_SCALES={expected})", codegen_grouped_matmul_gateup_swiglu_ub_w4a8(task))
                resources = self.spec.estimate_resources(p, selection.inner_block)
                normal = 205056 if m == 960 else 192640
                self.assertEqual(resources.ub_bytes, normal + (52224 if expected else 0))

    def test_native_k64_descriptor_view(self):
        p = problem()
        inputs = list(p.inputs)
        inputs[1] = inputs[1].reshape(4, 5, 32, 16, 32)
        p = TilingProblem(p.op_type, inputs, p.outputs, None, 32)
        self.assertEqual(self.resolve(p)[1].args["k"], 320)

    def test_invalid_shapes_types_and_aliases(self):
        for p in (problem(k=96), problem(n=192)):
            with self.assertRaises(ValueError):
                self.resolve(p)
        p = problem()
        outputs = list(p.outputs)
        outputs[3] = outputs[0][:, :256].contiguous()  # independent allocation is legal
        self.resolve(TilingProblem(p.op_type, p.inputs, outputs, None, 32))
        outputs[3] = outputs[0].reshape(-1)[:19 * 256].reshape(19, 256)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            self.resolve(TilingProblem(p.op_type, p.inputs, outputs, None, 32))
        inputs = list(p.inputs)
        inputs[2] = inputs[2].int()
        with self.assertRaises(ValueError):
            self.resolve(TilingProblem(p.op_type, inputs, p.outputs, None, 32))

    def test_glm_active_metadata_alias_is_a_valid_ordering_dependency(self):
        p = problem()
        inputs = list(p.inputs)
        # MoeInitRouting.__call__ returns (..., active, active).
        inputs[6] = inputs[5]
        model_problem = TilingProblem(p.op_type, inputs, p.outputs, None, 32)
        selection, runtime = self.resolve(model_problem)
        self.assertEqual(runtime.args["numExperts"], 4)
        self.assertEqual(runtime.args["m"], 19)
        self.assertEqual(selection.inner_block["BLOCK_SIZE_K"], 64)
        from triton_dist.mega_kernel_ascend.models_blade.tiling.types import TileFootprint
        for tile in range(runtime.tilecnt):
            self.assertEqual(self.spec.tile_footprint(None, tile, inputs[6]), TileFootprint.whole(inputs[6]))
        # Reject malformed shape/dtype combinations instead of accepting any
        # tensor just because the dependency carries no numerical values.
        for invalid in (torch.empty(4, dtype=torch.int32), torch.empty(5, dtype=torch.int64),
                        torch.empty(5), torch.empty(1, 5, dtype=torch.int32)):
            inputs[6] = invalid
            with self.subTest(shape=invalid.shape, dtype=invalid.dtype):
                with self.assertRaisesRegex(ValueError, "dependency"):
                    self.resolve(TilingProblem(p.op_type, inputs, p.outputs, None, 32))

    def test_invalid_runtime_controls(self):
        for attrs in ({"pipeline_depth": 0}, {"pipeline_depth": 3},
                      {"fused_tile_n": 64}, {"fused_tile_n": 512}, {"fused_tile_count": 0},
                      {"fused_tile_count": 33}, {"unexpected": 1}):
            with self.subTest(attrs=attrs), self.assertRaises(ValueError):
                self.resolve(problem(**attrs))

    def test_mx32_oracle_keeps_paired_groups_independent(self):
        from triton_dist.mega_kernel_ascend.test.ops.test_grouped_gateup_ub_epilogue import quant_reference
        values = torch.ones(3, 64, dtype=torch.bfloat16)
        values[0, 32:] = 256
        values[1, 0] = float("nan")
        values[2].zero_()
        quantized, scales = quant_reference(values)
        self.assertEqual(scales.tolist(), [[119, 127], [255, 119], [0, 0]])
        self.assertTrue(bool((quantized[0] == quantized[0, 0]).all()))
        self.assertTrue(bool((quantized[1, :32] == 0x7f).all()))
        self.assertTrue(bool((quantized[2] == 0).all()))

    def test_compute_has_no_old_kernel_or_native_compute_dependency(self):
        import ast
        from pathlib import Path
        source = Path(__file__).resolve().parents[2] / "kernels" / "grouped_matmul_gateup_swiglu_ub_w4a8.py"
        tree = ast.parse(source.read_text())
        imports = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
        self.assertTrue(all(module.startswith("triton.language") for module in imports))
        calls = [node.func.id for node in ast.walk(tree)
                 if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)]
        self.assertTrue(set(calls) <= {"min", "max", "set_flag", "wait_flag", "block_set_flag", "block_wait_flag"})
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        self.assertEqual(len(functions), 1)
        self.assertEqual(ast.unparse(functions[0].decorator_list[0]), "tla.jit")

    def test_pending_epilogue_drains_once_including_idle_workers(self):
        import ast
        import copy
        from pathlib import Path
        source = Path(__file__).resolve().parents[2] / "kernels" / "grouped_matmul_gateup_swiglu_ub_w4a8.py"
        tree = ast.parse(source.read_text())
        panel_loop = next(node for node in ast.walk(tree) if isinstance(node, ast.For)
                          and ast.unparse(node.target) == 'panel')
        start = next(i for i, node in enumerate(panel_loop.body) if isinstance(node, ast.Assign)
                     and ast.unparse(node.targets[0]) == 'consume')
        conditions = copy.deepcopy(panel_loop.body[start:start + 3])
        code = compile(ast.fix_missing_locations(ast.Module(body=conditions, type_ignores=[])),
                       '<production pending handoff>', 'exec')
        for count in (0, 1, 2, 3, 17):
            for stages in (1, 2):
                for panels in (1, 2, 3, 28):
                    for projections, batch in ((2, 1), (1, 1), (1, 2)):
                        consumed = []
                        for q in range(count + stages - 1):
                            for projection in range(projections):
                                for panel in range(panels + 1 if q < count else 1):
                                    state = dict(q=q, projection=projection, panel=panel,
                                                 count=count, stages=stages, panels=panels,
                                                 PROJECTIONS=projections, BATCH=batch)
                                    exec(code, state)
                                    if state['consume']:
                                        consumed.append(q - stages + 1)
                        self.assertEqual(consumed, list(range(count)))

    def test_device_task_mapping_covers_expert_panels_once(self):
        # Execute the production scalar scheduling AST on CPU. Do not maintain
        # a second TLA scheduler that could accidentally hide indexing defects.
        import ast
        import copy
        from contextlib import nullcontext
        from pathlib import Path
        from types import SimpleNamespace
        source = Path(__file__).resolve().parents[2] / "kernels" / "grouped_matmul_gateup_swiglu_ub_w4a8.py"
        tree = ast.parse(source.read_text())
        variant = next(node for node in tree.body if isinstance(node, ast.FunctionDef))
        start = next(i for i, node in enumerate(variant.body)
                     if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'columns')
        schedule = copy.deepcopy(variant.body[start:])
        loop = next(node for node in schedule if isinstance(node, ast.For)
                    and ast.unparse(node.target) == 'q')
        project = next(i for i, node in enumerate(loop.body) if isinstance(node, ast.For)
                       and ast.unparse(node.target) == 'projection')
        loop.body = loop.body[:project] + ast.parse(
            "if q < count: result.append((int(job), int(expert), int(row), int(rows), int(col), int(cols)))").body
        schedule = schedule[:schedule.index(loop) + 1]

        class DropDeviceCasts(ast.NodeTransformer):
            def visit_Call(self, node):
                node = self.generic_visit(node)
                if isinstance(node.func, ast.Attribute) and node.func.attr == 'to':
                    return node.func.value
                return node

        module = DropDeviceCasts().visit(ast.Module(body=schedule, type_ignores=[]))
        code = compile(ast.fix_missing_locations(module), '<production task schedule>', 'exec')

        class Pointer:
            def __init__(self, values, offset=0):
                self.values, self.offset = values, offset

            def __add__(self, offset):
                return Pointer(self.values, self.offset + offset)

            def __sub__(self, offset):
                return self + (-offset)

        runtime = SimpleNamespace(range=range, constexpr=int, view=lambda pointer, shape: pointer,
                                  load_scalar=lambda pointer, *, bypass_dcache=True: pointer.values[pointer.offset],
                                  scope=SimpleNamespace(cube=nullcontext))
        for counts in ([0, 1, 0, 17, 3, 0], [120] * 8, [1] * 8, [0, 1, 0, 3, 0],
                       [1] * 72, [1] * 32 + [40], [0] * 32 + [72], [1] * 31 + [41],
                       [63, 64, 65, 0, 127, 128, 129], [257, 0, 255],
                       [0] * 4, [1, 15, 16, 17, 31, 32, 33],
                       [1] * 56, [1] * 40 + [16, 16], [16] * 6, [0, 32, 0, 0, 0]):
            ends = []
            total = 0
            for count in counts:
                total += count
                ends.append(total)
            active = list(range(len(counts)))  # Include zero-size expert entries.
            for half_n in (64, 256, 576):
                for bn, bm in ((128, 16), (256, 16), (256, 32), (256, 64)):
                    expected = [(expert, ends[expert] - counts[expert] + offset,
                                 min(bm, counts[expert] - offset), col, min(bn, half_n - col))
                                for expert in active for offset in range(0, counts[expert], bm)
                                for col in range(0, half_n, bn)]
                    for lanes in (1, 7, 32):
                        for depth in (1, 2):
                            actual = []
                            for lane in range(lanes):
                                namespace = dict(BM=bm, BN=bn, half_n=half_n, K=6144 if total == 72 else 320, DEPTH=64,
                                    tileid=lane, tilecnt=lanes, active_count=len(active), m=total,
                                    active=Pointer([len(active), *active]), ends=Pointer(ends),
                                    stages=depth, result=actual, tla=runtime,
                                    block_wait_flag=lambda *args: None,
                                    MODE=SimpleNamespace(BLOCK=0), PIPE=SimpleNamespace(F=0))
                                exec(code, namespace)
                            actual.sort()
                            panels = [entry[1:] for entry in actual]
                            if (total, half_n, bm, bn, lanes) == (72, 256, 16, 256, 32) and len(active) >= lanes:
                                # The sparse MTP path keeps an expert's extra panels on its lane.
                                self.assertTrue(all(job % lanes == expert % lanes for job, expert, *_ in actual))
                                panels.sort()
                            self.assertEqual(panels, expected)

    def test_dependencies_cover_all_workers_and_ports(self):
        from triton_dist.mega_kernel_ascend.models_blade.tiling.types import TileFootprint
        p = problem(fused_tile_count=7)
        _, runtime = self.resolve(p)
        for tile in range(runtime.tilecnt):
            for tensor in (*p.inputs, *p.outputs):
                self.assertEqual(self.spec.tile_footprint(None, tile, tensor), TileFootprint.whole(tensor))


if __name__ == "__main__":
    unittest.main()
