"""Reproduce regs.size()=108 hang: native MX Dense down -> TD norm -> TD LMHead.

Extracted from b2e8d663; retains the 6144 x 154880 BF16 vocabulary weight.
"""
import argparse
import os

import torch

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingOptions


OPS = ["ascendc_matmulA5_fp8_transB", "add_rms_norm", "matmul_lmhead"]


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

    data, scale = quantize(values((8, 12288)))
    weight = values((12288, 6144)).to(torch.float8_e4m3fn)
    weight_scale = torch.full((6144, 384), 127, dtype=torch.uint8)
    down = empty((8, 6144))
    builder.make_ascendc_matmul_mxfp8_colmajor(
        data.to(device), weight.T.contiguous().to(device),
        scale.reshape(8, -1).to(device), weight_scale.to(device), down,
        tiling_options=TilingOptions())
    normalized, summed = empty(down.shape), empty(down.shape)
    builder.make_add_rms_norm(
        down, torch.zeros(down.shape, dtype=torch.bfloat16, device=device),
        torch.ones(6144, dtype=torch.bfloat16, device=device),
        normalized, summed, empty((8, 1), torch.float32), rms_eps=1e-5)
    # Materialize the 1.9 GB vocabulary weight on device, not in host RAM.
    weight = values((6144, 1)).to(device).expand(6144, 154880).contiguous()
    builder.make_matmul_lmhead(normalized, weight, empty((8, 154880)))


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
        print("[RUN] matmul_lmhead", flush=True)
        builder.run(device_id=0)
        torch.npu.synchronize()
        print("[RUN_DONE] matmul_lmhead (execution only)", flush=True)
    finally:
        builder.finalize()


if __name__ == "__main__":
    main()
