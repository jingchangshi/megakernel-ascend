# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Auto-tiling check for fused RMSNorm + dynamic MXFP8 quantization.
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_rms_norm_dynamic_mxfp8_blade_auto
# CONDITION: ASCEND

import os
import struct

import torch
from triton import cdiv

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingOptions,
    TilingRequest,
)
from triton_dist.mega_kernel_ascend.test.ops.test_rms_norm_dynamic_mxfp8_blade import (
    BLOCK_M,
    BLOCK_N,
    EPSILON,
    M,
    N,
    check_outputs,
    make_inputs,
)


def make_builder() -> ModelBuilder:
    """Create a deterministic analytical auto-tiling builder."""
    return ModelBuilder(
        tiling_options=TilingOptions(prune=True),
        hardware=HardwareProfile.pinned("950"),
    )


def check_codegen(builder: ModelBuilder, src: str, *, op_src=None) -> None:
    """Validate auto-tiling selection and generated compute parameters."""
    if op_src is None:
        op_src = src
    resolved = builder.tiling_table()[0]
    tile_rows = resolved.tile_geometry["TILE_ROWS"]
    assert (
        "rms_norm_dynamic_mxfp8_compute(ios, args, tileid, tilecnt, "
        f"BLOCK_M={BLOCK_M}, BLOCK_N={BLOCK_N}, EPSILON={EPSILON}, CACHE_N=0)"
    ) in op_src
    assert resolved.inner_block == {
        "BLOCK_M": BLOCK_M,
        "BLOCK_N": BLOCK_N,
    }
    assert tile_rows > 0
    assert resolved.tilecnt == cdiv(M, tile_rows)
    assert (resolved.tilecnt - 1) * tile_rows < M
    assert struct.unpack("<3i", resolved.packed_args) == (M, N, tile_rows)

    decision = builder.tiling_report()[0]
    assert decision.origin == "provisional"
    assert decision.candidate_count > 1
    assert decision.hardware_source == "pinned"


def check_config_overrides(device="npu") -> None:
    """Defaults must not replace configs; caching follows selected blocks."""
    from triton_dist.mega_kernel_ascend.models_blade.tasks.rms_norm_dynamic_mxfp8 import (
        codegen_rms_norm_dynamic_mxfp8,
    )

    _, _, x, gamma = make_inputs(device, m=17, n=2048)
    y = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scale = torch.empty((17, 64), dtype=torch.uint8, device=device)
    for mode in ("default", "configs", "set_configs", "tiling_options", "request", "pins", "cached_config"):
        builder = ModelBuilder(autotune=False, hardware=HardwareProfile.pinned("950"))
        config = {"BLOCK_M": 8, "BLOCK_N": 256, "TILE_ROWS": 8}
        if mode == "cached_config":
            config["BLOCK_M"] = 1
        kwargs = {}
        if mode in ("configs", "cached_config"):
            kwargs["configs"] = [config]
        elif mode == "set_configs":
            builder.set_configs("rms_norm_dynamic_mxfp8", [config])
        elif mode == "tiling_options":
            kwargs["tiling_options"] = TilingOptions(autotune=False, configs=[config])
        elif mode == "request":
            kwargs["tiling"] = TilingRequest(
                inner_block={"BLOCK_M": 8, "BLOCK_N": 256},
                tile_geometry={"TILE_ROWS": 8})
        elif mode == "pins":
            kwargs.update(config)
        try:
            builder.make_rms_norm_dynamic_mxfp8(x, gamma, y, scale, **kwargs)
            resolved = builder.tiling_table()[0]
            expected = ({"BLOCK_M": 1, "BLOCK_N": 2048}
                        if mode == "default" else
                        {name: config[name] for name in ("BLOCK_M", "BLOCK_N")})
            assert dict(resolved.inner_block) == expected, (mode, resolved.inner_block)
            if mode != "default":
                assert resolved.tile_geometry["TILE_ROWS"] == 8, mode
            cache_n = 2048 if expected["BLOCK_M"] == 1 else 0
            emitted = codegen_rms_norm_dynamic_mxfp8(builder._op_table[0])
            assert f"CACHE_N={cache_n}" in emitted, (mode, emitted)
        finally:
            builder.finalize()


def main() -> None:
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = 0
    torch.npu.set_device(device_id)
    check_config_overrides()

    x_cpu, gamma_cpu, x, gamma = make_inputs()
    y = torch.empty(M, N, dtype=torch.float8_e4m3fn, device="npu")
    y.view(torch.uint8).fill_(0xFF)
    y_scale = torch.full(
        (M, (N + 31) // 32), 0xFF, dtype=torch.uint8, device="npu"
    )

    builder = make_builder()
    try:
        builder.make_rms_norm_dynamic_mxfp8(
            x, gamma, y, y_scale, epsilon=EPSILON
        )
        src, op_src = compile_exported(builder)
        check_codegen(builder, src, op_src=op_src)
        builder.run(device_id=device_id)
        check_outputs(x_cpu, gamma_cpu, y, y_scale)
    finally:
        builder.finalize()

    print("[PASS] rms_norm_dynamic_mxfp8 auto-tiling check passed")


if __name__ == "__main__":
    main()
