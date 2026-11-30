# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Compile and link A5 callers against the installed AscendC objects offline."""
from pathlib import Path

import pytest
import triton
import triton.language as tl
from triton.backends.ascend.compiler import get_libdevice
from triton.backends.ascend.device_object import file_digest
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton_dist.mega_kernel_ascend.kernels import ascendc
from triton_dist.mega_kernel_ascend.kernels.ascendc.device import CORE_TYPE
from triton_dist.mega_kernel_ascend.models_blade import MEGA_BACKEND


@triton.jit
def _caller(ios, args, tile_id, tile_cnt, SYMBOLS: tl.constexpr):
    for i in tl.static_range(len(SYMBOLS)):
        ascendc.call(SYMBOLS[i], (ios, args, tile_id, tile_cnt))


@pytest.mark.parametrize("symbols", [
    ("dtile_ascendc_add",),
    ("dtile_ascendc_matmulA5",),
    tuple(symbol for symbol in CORE_TYPE if symbol.startswith("dtile_ascendc_")),
], ids=["vector", "cube", "all-in-mix"])
def test_native_ascendc_link(symbols):
    directory = Path(get_libdevice()).parent
    if not any(directory.glob("dtile_ascendc_*.c310.o")):
        pytest.skip("build with TRITON_ENABLE_ASCENDC_OPS=ON to install the AscendC helpers")
    expected = {file_digest(directory / f"{symbol}.c310.o") for symbol in symbols}
    source = ASTSource(_caller, {"ios": "u64", "args": "u64", "tile_id": "i32", "tile_cnt": "i32",
                                 "SYMBOLS": "constexpr"}, {"SYMBOLS": symbols})
    kernel = triton.compile(source, target=GPUTarget(MEGA_BACKEND, "Ascend950PR_9579", 0), options={"num_stages": 1})
    assert kernel.asm["npubin"][:4] == b"\x7fELF"
    assert set(kernel.metadata.device_objects) == expected


def test_fused_ascendc_import(tmp_path, monkeypatch):
    """A compiled fusion wrapper is the only caller of the AscendC add object."""
    import json
    import torch

    from triton_dist.mega_kernel_ascend.models_blade import model_builder

    helper = Path(get_libdevice()).with_name("dtile_ascendc_add.c310.o")
    if not helper.is_file():
        pytest.skip("build with TRITON_ENABLE_ASCENDC_OPS=ON to install the AscendC helpers")
    monkeypatch.setattr(model_builder, "mega_target", lambda: GPUTarget(MEGA_BACKEND, "Ascend950PR_9579", 0))
    builder = model_builder.ModelBuilder(memory_policy="planned", enable_static_fusion=True)
    try:
        x, rhs, output = (torch.empty((4, 256), dtype=torch.bfloat16) for _ in range(3))
        intermediate = builder.intermediate("intermediate", like=x)
        builder.make_ascendc_add(x, rhs, intermediate)
        builder.make_ascendc_add(intermediate, rhs, output)
        builder.compile_ops(tmp_path)
        builder.compile()

        report = builder.compilation_report()
        assert report["fusion"]["groups"] == 1
        binary = Path(report["whole_graph"]["object_file"])
        metadata = json.loads(binary.with_suffix(".json").read_text())
        assert not metadata.get("device_objects")
        assert metadata["extern_device_objects"] == [file_digest(helper)]
        assert binary.read_bytes().startswith(b"\x7fELF")
    finally:
        builder.finalize()


def test_planned_collective_exports_link(tmp_path, monkeypatch):
    import subprocess
    import torch

    from triton_dist.mega_kernel_ascend.models_blade import compiler, model_builder

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache with spaces"))
    runtime = tmp_path / "runtime, with spaces"
    runtime.symlink_to(Path(get_libdevice()).parent, target_is_directory=True)
    monkeypatch.setattr(compiler, "get_tritondist", lambda arch: str(runtime))
    target = GPUTarget(MEGA_BACKEND, "Ascend950PR_9579", 0)
    monkeypatch.setattr(model_builder, "mega_target", lambda: target)
    builder = model_builder.ModelBuilder(rank=0, world_size=2, memory_policy="planned", enable_static_fusion=False)
    try:
        local = builder.managed_input("local", shape=(4, 256), dtype=torch.bfloat16, device="npu:0")
        reduced = builder.intermediate("reduced", like=local)
        gathered = builder.intermediate("gathered", shape=(4, 512), dtype=local.dtype, device=local.device)
        builder.make_allreduce(local, reduced)
        builder.make_all_gather(reduced, gathered)
        builder.compile_ops(tmp_path)
        builder.compile()
        binary = Path(builder.compilation_report()["whole_graph"]["object_file"])
        assert binary.read_bytes()[16:18] == b"\x02\x00"
        assert not subprocess.check_output(["llvm-nm", "--undefined-only", binary]).strip()
    finally:
        builder.finalize()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
