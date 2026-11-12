"""Reproduce regs.size()=108 hang: native MLA sibling + two TD DSA projections.

Extracted from b2e8d663, model-size fragment; no checkpoint or full model.
"""
import argparse
import os

import torch

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile, TilingOptions


OPS = ["ascendc_matmul_rope", "add_rms_norm",
       "matmul_colmajor", "matmul_colmajor"]


def build_graph(builder, device):
    def empty(shape, dtype=torch.bfloat16):
        return torch.empty(shape, dtype=dtype, device=device)

    def values(shape):
        return torch.randint(-4, 5, shape).float().div(16).bfloat16().to(device)

    # Independent native MIX sibling: deliberately no data edge to DSA.
    anchor = values((8, 16384)).float()
    weight = values((64, 192, 512))
    builder.make_ascendc_matmul_rope(
        anchor, weight,
        torch.zeros((8, 64), dtype=torch.bfloat16, device=device),
        torch.ones((8, 64), dtype=torch.bfloat16, device=device),
        empty((8, 64, 576)), empty((8, 12288)), tiling_options=TilingOptions())

    hidden = values((8, 6144))
    normalized, summed = empty(hidden.shape), empty(hidden.shape)
    builder.make_add_rms_norm(
        hidden, torch.zeros_like(hidden),
        torch.ones(6144, dtype=torch.bfloat16, device=device),
        normalized, summed, empty((8, 1), torch.float32), rms_eps=1e-5)
    for width in (128, 32):
        builder.make_matmul_colmajor(normalized, values((width, 6144)), empty((8, width)))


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
        print("[RUN] matmul_colmajor", flush=True)
        builder.run(device_id=0)
        torch.npu.synchronize()
        print("[RUN_DONE] matmul_colmajor (execution only)", flush=True)
    finally:
        builder.finalize()


if __name__ == "__main__":
    main()
