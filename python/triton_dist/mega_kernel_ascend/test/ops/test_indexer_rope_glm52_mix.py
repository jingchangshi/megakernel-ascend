# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Original four-op mix graph with contiguous split/join RoPE.

Default device: npu:1. Run in a fresh process on Ascend 950.
Q comes from FP8 Matmul; K comes from BF16 Matmul -> LayerNorm.
Uses the production indexer_rope registration (no runtime replacement).
Checks RoPE against final producer buffers, not full producer accuracy.
--build-only prints graph diagnostics without compilation or execution.
"""
import argparse
import ast
from collections import Counter
from pathlib import Path
import subprocess
import os

import torch
import torch_npu  # noqa: F401

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingOptions



OPS = ["ascendc_matmulA5_fp8_transB", "ascendc_matmulA5", "layer_norm_v4"]


def quantize(x):
    """CPU BF16 -> per-32 E4M3/E8M0 input fixture, as in the original repro."""
    blocks = x.reshape(x.shape[0], -1, 32)
    maximum = ((blocks.view(torch.int16).int() >> 7) & 255).amax(-1)
    shared = (maximum - 135).clamp(-127, 127)
    reciprocal = torch.ldexp(torch.ones_like(shared, dtype=torch.float32), -shared)
    data = (blocks.float() * reciprocal.unsqueeze(-1)).clamp(-448, 448)
    return (data.to(torch.float8_e4m3fn).reshape(x.shape),
            (shared + 127).to(torch.uint8).reshape(x.shape[0], -1, 2))


def build_graph(builder, device):
    def empty(shape, dtype=torch.bfloat16):
        return torch.empty(shape, dtype=dtype, device=device)

    def values(shape):
        return torch.randint(-4, 5, shape).float().div(16).bfloat16()

    data, scale = quantize(values((8, 2048)))
    weight = values((2048, 4096)).to(torch.float8_e4m3fn)
    weight_scale = torch.full((4096, 64), 127, dtype=torch.uint8)
    query = empty((8, 4096))
    builder.make_ascendc_matmul_mxfp8_colmajor(
        data.to(device), weight.T.contiguous().to(device),
        scale.reshape(8, -1).to(device), weight_scale.to(device), query,
        tiling_options=TilingOptions())
    hidden, weight = values((8, 6144)), values((128, 6144))
    key, normalized_key = empty((8, 128)), empty((8, 128))
    builder.make_ascendc_matmul(hidden.to(device), weight.T.contiguous().to(device), key,
                              tiling_options=TilingOptions())
    mean, rstd = empty((8, 1), torch.float32), empty((8, 1), torch.float32)
    builder.make_layer_norm_v4(
        key, torch.tensor([128], dtype=torch.int64, device=device),
        torch.ones(128, device=device), torch.zeros(128, device=device), normalized_key,
        mean, rstd, epsilon=1e-5)
    outputs = {'query': query, 'key': key, 'normalized_key': normalized_key,
               'mean': mean, 'rstd': rstd}
    positions = torch.arange(8, dtype=torch.int64)
    angles = torch.arange(4096).float()[:, None] * torch.pow(
        1000000., -torch.arange(32).float()[None, :] / 32)
    cache = torch.cat((angles.cos(), angles.sin()), -1).bfloat16()
    query_out, key_out = empty((8, 32, 128)), empty((8, 1, 128))
    query_out.fill_(float('nan'))
    key_out.fill_(float('nan'))
    q_view = query.reshape(8, 32, 128)
    k_view = normalized_key.reshape(8, 1, 128)
    assert q_view.data_ptr() == query.data_ptr()
    assert k_view.data_ptr() == normalized_key.data_ptr()
    builder.make_indexer_rope(
        positions.to(device), q_view, k_view, cache.to(device), query_out, key_out)
    rope_op = builder._op_table[max(builder._op_table)]
    registered_inputs = rope_op.io_tensors[0]
    assert registered_inputs[1].data_ptr() == query.data_ptr()
    assert registered_inputs[2].data_ptr() == normalized_key.data_ptr()
    print('[ROPE_INPUTS] real producer outputs: Q=FP8 Matmul, K=LayerNorm', flush=True)
    print('[WIRING_CHECK] Q=', hex(q_view.data_ptr()),
          'K=', hex(k_view.data_ptr()), 'producer addresses match', flush=True)
    outputs.update(query_rope=query_out, key_rope=key_out)
    rope_inputs = (positions, cache)
    return outputs, rope_inputs


def report_tile_dependencies(tile_graph):
    """Report the graph sent to the scheduler without changing execution."""
    nodes = {node.id: node for node in tile_graph.nodes}
    pairs = Counter((nodes[edge.src].op_id, nodes[edge.dst].op_id)
                    for edge in tile_graph.edges)
    print('[TILE_DEPENDENCIES] nodes=', len(nodes), 'edges=', len(tile_graph.edges),
          'op_pair_edge_counts=', dict(sorted(pairs.items())), flush=True)
    assert {node.op_id for node in tile_graph.nodes} == {0, 1, 2, 3}
    assert set(pairs) == {(0, 3), (1, 2), (2, 3)}, f'Unexpected edges: {dict(pairs)}'
    required = [(1, 2, 'BF16 Matmul -> LayerNorm')]
    required += [(0, 3, 'FP8 Matmul -> RoPE Q'), (2, 3, 'LayerNorm -> RoPE K')]
    all_missing = {}
    for src_op, dst_op, label in required:
        protected = {edge.dst for edge in tile_graph.edges
                     if nodes[edge.src].op_id == src_op and nodes[edge.dst].op_id == dst_op}
        missing = sorted(node.tile_id for node in tile_graph.nodes
                         if node.op_id == dst_op and node.id not in protected)
        all_missing[(src_op, dst_op)] = missing
        print('[TILE_DEPENDENCIES]', label, 'consumer tiles without a direct predecessor=',
              missing, flush=True)
        assert not missing, f'{label}: missing predecessors for tiles {missing}'
    # Presence of a predecessor alone does not prove complete producer coverage.
    return all_missing



def check_rope_outputs(outputs, rope_inputs):
    """Check RoPE against the final producer buffers, not full-model accuracy."""
    positions, cache = rope_inputs
    trig = cache[positions].float()[:, None, :]
    for source_name, result_name, heads in [('query', 'query_rope', 32),
                                            ('normalized_key', 'key_rope', 1)]:
        source = outputs[source_name].cpu().reshape(8, heads, 128)
        want = source.clone()
        even, odd = source[..., :64:2].float(), source[..., 1:64:2].float()
        want[..., :64:2] = (even * trig[..., :32] - odd * trig[..., 32:]).bfloat16()
        want[..., 1:64:2] = (odd * trig[..., :32] + even * trig[..., 32:]).bfloat16()
        actual = outputs[result_name].cpu()
        print('[ROPE_CHECK]', result_name, 'max_abs_error=',
              (actual.float() - want.float()).abs().max().item(), flush=True)
        torch.testing.assert_close(actual[..., :64], want[..., :64], rtol=1e-2, atol=1e-2)
        assert torch.equal(actual[..., 64:].contiguous().view(torch.int16),
                           source[..., 64:].contiguous().view(torch.int16)), result_name + ': NoPE changed'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=1)
    parser.add_argument('--build-only', action='store_true')
    options = parser.parse_args()
    os.environ["TRITON_MEGAKERNEL"] = "1"
    os.environ["BLADE_KEEP_GRAPH_DUMPS"] = "1"
    os.environ["BLADE_KEEP_GENERATED_SRC"] = "1"
    torch.npu.set_device(options.device)
    torch.manual_seed(20261012)
    revision = subprocess.run(
        ['git', '-C', str(Path(__file__).resolve().parent), 'rev-parse', 'HEAD'],
        capture_output=True, text=True, check=False)
    print('[ENV] revision=', revision.stdout.strip() or 'unknown',
          'torch=', torch.__version__, 'torch_npu=', getattr(torch_npu, '__version__', 'unknown'),
          'builder=', __import__(ModelBuilder.__module__, fromlist=['']).__file__, flush=True)
    builder = ModelBuilder(auto_declare=False, hardware=HardwareProfile.pinned("950"),
                           tiling_options=TilingOptions(prune=True))
    stage = 'build'
    try:
        outputs, rope_inputs = build_graph(builder, f"npu:{options.device}")
        expected_ops = OPS + ['indexer_rope']
        label = 'original four-op mix, real producer Q/K, contiguous split/join RoPE'
        print('[CASE]', label, 'device=', options.device, flush=True)
        assert [op.op_type for op in builder._op_table.values()] == expected_ops
        from triton_dist.mega_triton_kernel.core.op_graph import deserialize_opgraph
        graph = deserialize_opgraph(builder.build_opgraph())
        for node in graph.ops:
            print('[OPGRAPH_DEPENDENCIES]', node.id, node.type,
                  'predecessors=', node.depend_ops_id,
                  '(may be omitted by opgraph_omit_deps)', flush=True)
        # OpGraph deliberately omits dependencies by default. The runtime reads
        # the separately serialized TileGraph, so an empty OpGraph list is not
        # evidence of missing scheduler dependencies.
        from triton_dist.mega_triton_kernel.core.tile_graph import deserialize_tilegraph
        report_tile_dependencies(deserialize_tilegraph(builder.build_tilegraph()))
        for op_id, resolved in builder.tiling_table().items():
            print('[TILING]', op_id, builder._op_table[op_id].op_type,
                  dict(resolved.runtime.args), 'inner_block=', dict(resolved.inner_block),
                  'tilecnt=', resolved.tilecnt, flush=True)
        for op_id, op in builder._op_table.items():
            for role, tensors in zip(('input', 'output'), op.io_tensors):
                for index, tensor in enumerate(tensors):
                    print('[IO]', op_id, role, index, tuple(tensor.shape), tensor.dtype,
                          'stride=', tensor.stride(), 'addr=', hex(tensor.data_ptr()), flush=True)
        if options.build_only:
            print('[BUILD_ONLY_DONE] no compilation or launch requested', flush=True)
            return
        stage = 'compile'
        print("[COMPILE]", expected_ops, flush=True)
        source, op_src = compile_exported(builder)
        calls = {
            node.func.id
            for node in ast.walk(ast.parse(op_src))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        assert "indexer_rope_compute" in calls, "Production RoPE compute not dispatched"
        print("[DISPATCH_CHECK] production indexer_rope selected", flush=True)
        print("[COMPILED_MODE]", builder._compiled_mix_mode, flush=True)
        assert builder._compiled_mix_mode == "mix", "Expected actual compiled mix mode"
        assert 'dl.ascend.dcci(lctx.v_ref, ENTIRE_DATA_CACHE' not in source, \
            'model task-completion DCCI must remain removed'
        print('[SYNC_SOURCE] debug_barrier=', 'tl.debug_barrier()' in source,
              'entire_cache_dcci=', False,
              '(control-plane DCCI remains in task context)', flush=True)
        stage = 'pre-run synchronize'
        torch.npu.synchronize()
        stage = 'run'
        print('[RUN]', label, flush=True)
        builder.run(device_id=options.device)
        stage = 'post-run synchronize'
        torch.npu.synchronize()
        print('[RUN_DONE]', label, flush=True)
        stage = 'output finiteness check'
        for name, tensor in outputs.items():
            host = tensor.cpu().float()
            finite = torch.isfinite(host).all().item()
            print('[CHECK]', name, 'finite=', finite, 'min=', host.min().item(),
                  'max=', host.max().item(), flush=True)
            assert finite, f'{name}: non-finite output'
        stage = 'RoPE numerical check against final producer outputs'
        check_rope_outputs(outputs, rope_inputs)
        print('[PASS] original four-op mix execution, finite producer outputs, RoPE consistency and exact NoPE passthrough; matmul/LayerNorm accuracy not checked',
              flush=True)
    except Exception:
        print('[FAIL] stage=', stage, flush=True)
        raise
    finally:
        builder.finalize()


if __name__ == "__main__":
    main()
