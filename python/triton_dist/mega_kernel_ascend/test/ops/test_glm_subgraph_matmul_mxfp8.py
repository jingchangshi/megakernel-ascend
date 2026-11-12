"""Exercise TD quant/Q-A, norm/Q-B and native MLA MIX without cast nodes.

Model-sized fragments extracted from b2e8d663. BF16-to-FP32 boundaries are
separate input fixtures, not claimed as connected producer/consumer edges.
"""
import argparse
import os

import torch

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingOptions


OPS = ["dynamic_mx_quant", "matmul_mxfp8",
       "rms_norm_dynamic_mxfp8", "matmul_mxfp8", "ascendc_matmul_rope"]


def build_graph(builder, device):
    def empty(shape, dtype=torch.bfloat16):
        return torch.empty(shape, dtype=dtype, device=device)

    def values(shape):
        return torch.randint(-4, 5, shape).float().div(16).bfloat16()

    def nz_weight(n, k):
        logical = values((n, k)).to(torch.float8_e4m3fn)
        return logical.reshape(n // 32, 32, k // 16, 16).permute(
            0, 2, 3, 1).contiguous().to(device)

    data, scale = empty((8, 6144), torch.float8_e4m3fn), empty((8, 96, 2), torch.uint8)
    builder.make_dynamic_mx_quant(values((8, 6144)).to(device), data, scale)
    weight = nz_weight(2048, 6144)
    weight_scale = torch.full((2048, 192), 127, dtype=torch.uint8, device=device)
    q_a = empty((8, 2048), torch.float32)
    builder.make_matmul_mxfp8(data, weight, scale.reshape(8, -1), weight_scale, q_a)
    # Keep the norm input as an independent initialized fixture.
    q_a_fp32 = values(q_a.shape).float().to(device)
    data, scale = empty((8, 2048), torch.float8_e4m3fn), empty((8, 64), torch.uint8)
    builder.make_rms_norm_dynamic_mxfp8(
        q_a_fp32, torch.ones(2048, dtype=torch.bfloat16, device=device),
        data, scale, epsilon=1e-5)
    weight = nz_weight(16384, 2048)
    weight_scale = torch.full((16384, 64), 127, dtype=torch.uint8, device=device)
    q_b = empty((8, 16384), torch.float32)
    builder.make_matmul_mxfp8(data, weight, scale, weight_scale, q_b)
    weight = values((64, 192, 512)).to(device)
    # The native MLA branch likewise consumes an explicit FP32 fixture.
    q_b_fp32 = values(q_b.shape).float().to(device)
    builder.make_ascendc_matmul_rope(
        q_b_fp32, weight,
        torch.zeros((8, 64), dtype=torch.bfloat16, device=device),
        torch.ones((8, 64), dtype=torch.bfloat16, device=device),
        empty((8, 64, 576)), empty((8, 12288)), tiling_options=TilingOptions())


def compile_graph(builder, sync_mode):
    """Test-only compiler override; preserves the graph, tiling and launcher."""
    import json
    from unittest.mock import patch
    import triton
    from triton.backends.ascend.compiler import NPUOptions

    overrides = ({"sync_solver": False, "inject_barrier_all": True}
                 if sync_mode == "barrier-all" else {})
    if sync_mode not in ("default", "barrier-all"):
        raise ValueError(f"unknown sync mode: {sync_mode}")
    missing = overrides.keys() - NPUOptions.__dataclass_fields__.keys()
    if missing:
        raise RuntimeError(f"backend cannot run sync control; missing options: {sorted(missing)}")
    original_compile = triton.compile

    def compile_with_sync(*values, **kwargs):
        kwargs["options"] = {**kwargs.get("options", {}), **overrides}
        print(
            "[SYNC_COMPILE] "
            + json.dumps(
                {"mode": sync_mode, "options": kwargs["options"]},
                sort_keys=True,
                default=str,
            ),
            flush=True,
        )
        compiled = original_compile(*values, **kwargs)
        for key, expected in overrides.items():
            if getattr(compiled.metadata, key, None) != expected:
                raise RuntimeError(f"compiler did not retain {key}={expected}")
        return compiled

    with patch.object(triton, "compile", side_effect=compile_with_sync):
        return compile_exported(builder, options={"*": overrides})[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sync-mode", choices=("default", "barrier-all"), default="default",
                        help="Same mixed graph; change compiler synchronization only")
    args = parser.parse_args(argv)
    os.environ["TRITON_MEGAKERNEL"] = "1"
    torch.npu.set_device(0)
    torch.manual_seed(20261012)
    builder = ModelBuilder(auto_declare=False, hardware=HardwareProfile.pinned("950"),
                           tiling_options=TilingOptions(prune=True))
    try:
        build_graph(builder, "npu:0")
        assert [op.op_type for op in builder._op_table.values()] == OPS
        print("[COMPILE]", OPS, flush=True)
        compile_graph(builder, args.sync_mode)
        torch.npu.synchronize()
        print("[RUN] matmul_mxfp8", flush=True)
        builder.run(device_id=0)
        torch.npu.synchronize()
        print("[RUN_DONE] matmul_mxfp8 (execution only)", flush=True)
    finally:
        builder.finalize()


if __name__ == "__main__":
    main()
