# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Device functions, tiling and references shared by decentralized NPU tests."""

from pathlib import Path

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from triton_dist.language.extra.ascend.device_export import DeviceFunction
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingProblem,
    TilingRequest,
    get_tiling_spec,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling.selector import resolve_request


_FORBIDDEN_LIBS = (
    "libaicpu_manager",
    "libmega",
    "libdefault_callback",
    "libskip_inactive_callback",
    "libprint_callback",
)


def _assert_clean_process_maps() -> list[str]:
    maps_text = Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace")
    matched = sorted({
        line.strip().split()[-1]
        for line in maps_text.splitlines()
        if any(token in line for token in _FORBIDDEN_LIBS)
    })
    assert not matched, f"Forbidden AICPU/callback libs loaded: {matched}"
    return matched


def _compile_ta_fn(
    fn,
    *,
    core: str,
    npu_target: GPUTarget,
    tmpdir: Path,
    symbol: str,
    disable_auto_inject_block_sync: bool = True,
    num_stages: int | None = None,
    constants: dict | None = None,
) -> DeviceFunction:
    sig = {"ios": "u64", "args": "u64", "tileid": "i32", "tilecnt": "i32"}
    source_type = getattr(type(fn), "ASTSource", None)
    if source_type is not None and constants is not None:
        src = source_type(fn, {**sig, **dict.fromkeys(constants, "constexpr")}, constants)
    else:
        src = ASTSource(fn, sig)
    lib = triton.compile(
        src,
        target=npu_target,
        options={
            "disable_auto_inject_block_sync": disable_auto_inject_block_sync,
            **({"num_stages": num_stages} if num_stages is not None else {}),
            "emit": "obj",
            "output_file": str(tmpdir / f"{symbol}.o"),
            "export_symbol": symbol,
        },
    )
    return DeviceFunction(lib, core, npu_target.arch)


def _resolve_op(spec_key: str, inputs, outputs, request_dict=None):
    hw = HardwareProfile.pinned("950")
    spec = get_tiling_spec(spec_key)
    op_type = spec_key.split(".")[0]
    problem = TilingProblem(
        op_type=op_type,
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        hardware=hw,
        intended_block_dim=28,
    )
    req = TilingRequest(**(request_dict or {}))
    return resolve_request(spec, problem, req)


def _matmul_rope_reference(x: torch.Tensor, w: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    bs, h = x.shape[0], w.shape[0]
    qc, qn = w.shape[1], w.shape[2]
    qr = sin.shape[1]
    seg = x.view(bs, h, qc + qr)
    ref = torch.empty((bs, h, qn + qr), dtype=torch.float32, device=x.device)
    x_qc = seg[:, :, :qc].to(torch.bfloat16).float()
    ref[:, :, :qn] = torch.einsum("bhk,hkn->bhn", x_qc, w.float())
    half = qr // 2
    x_qr = seg[:, :, qc:].to(torch.bfloat16).float()
    even = x_qr[:, :, 0::2]
    odd = x_qr[:, :, 1::2]
    lo = even * cos[:, :half].float().unsqueeze(1) - odd * sin[:, :half].float().unsqueeze(1)
    hi = odd * cos[:, half:].float().unsqueeze(1) + even * sin[:, half:].float().unsqueeze(1)
    rope_out = torch.empty((bs, h, qr), dtype=torch.float32, device=x.device)
    rope_out[:, :, 0::2] = lo
    rope_out[:, :, 1::2] = hi
    ref[:, :, qn:] = rope_out
    return ref.to(torch.bfloat16)
