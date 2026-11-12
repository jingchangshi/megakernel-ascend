"""Reproduce sync failure 0x7bc87: native DSA Q/K -> TD LayerNorm/IndexerRoPE.

Extracted from b2e8d663; eight tokens, 32 Q heads, one K head, 4096-row cache.
"""
import os

import torch

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingOptions


OPS = ["ascendc_matmulA5_fp8_transB", "ascendc_matmulA5", "layer_norm_v4", "indexer_rope"]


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
    builder.make_layer_norm_v4(
        key, torch.tensor([128], dtype=torch.int64, device=device),
        torch.ones(128, device=device), torch.zeros(128, device=device), normalized_key,
        empty((8, 1), torch.float32), empty((8, 1), torch.float32), epsilon=1e-5)
    positions = torch.arange(8, dtype=torch.int64)
    angles = torch.arange(4096).float()[:, None] * torch.pow(
        1000000., -torch.arange(32).float()[None, :] / 32)
    cache = torch.cat((angles.cos(), angles.sin()), -1).bfloat16()
    builder.make_indexer_rope(positions.to(device), query.reshape(8, 32, 128),
                              normalized_key.reshape(8, 1, 128), cache.to(device),
                              empty((8, 32, 128)), empty((8, 1, 128)))


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    torch.npu.set_device(0)
    torch.manual_seed(20261012)
    builder = ModelBuilder(auto_declare=False, hardware=HardwareProfile.pinned("950"),
                           tiling_options=TilingOptions(prune=True))
    try:
        build_graph(builder, "npu:0")
        assert [op.op_type for op in builder._op_table.values()] == OPS
        print("[COMPILE]", OPS, flush=True)
        compile_exported(builder)
        torch.npu.synchronize()
        print("[RUN] indexer_rope", flush=True)
        builder.run(device_id=0)
        torch.npu.synchronize()
        print("[RUN_DONE] indexer_rope (execution only)", flush=True)
    finally:
        builder.finalize()


if __name__ == "__main__":
    main()
