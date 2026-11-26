# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# OpGraph docking sample: Ascend-shaped final_norm + lm_head (ranks==1).
#
# Mirrors Ascend ``buildLMHead(mlpOutput, residual)`` without AllGather:
#   add_rms_norm -> StaticOpResult<3>: y[M,H], x[M,H], rstd[M,1]
#   matmul_lmhead(y, lm_head.weight) -> logits
#
# Ascend tiling derives dimExtents from op.outputs -> Tensor.desc.shape; the bin
# must carry non-empty shapes on every add_rms_norm output (ports y/x/rstd).
#
# Weight layout follows Ascend: lm_head.weight is ``[V, H]``.
# Default shapes are Qwen3-30B-A3B decode (B*S=1, H=2048, V=151936).
#
# Run (``-p`` required; ``--write-golden`` regenerates checked-in bins):
#   python -m triton_dist.mega_kernel_ascend.test.ops.test_lmhead_opgraph -p A3
#   python -m triton_dist.mega_kernel_ascend.test.ops.test_lmhead_opgraph -p 950
#   python -m triton_dist.mega_kernel_ascend.test.ops.test_lmhead_opgraph -p A3 --write-golden
from __future__ import annotations

import argparse
import os
import tempfile

import torch

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_triton_kernel.core.op_graph import (
    DType,
    MemoryPool,
    build_opgraph_from_graph,
    deserialize_opgraph,
    serialize_opgraph,
)

_OPS_DIR = os.path.dirname(__file__)
_EXPECTED_OPGRAPH = {
    "A3": os.path.join(_OPS_DIR, "lmhead_opgraph.expected.bin"),
    "950": os.path.join(_OPS_DIR, "lmhead_opgraph.950.expected.bin"),
}
_PLATFORMS = tuple(sorted(_EXPECTED_OPGRAPH))

_NORM_WEIGHT_EXTERNAL_ADDR = 0x12C0C0011000
_LM_HEAD_WEIGHT_EXTERNAL_ADDR = 0x12C0C0012000

_DEFAULT_M = 1
_DEFAULT_H = 2048
_DEFAULT_V = 151936
_RMS_EPS = 1e-6

_ATOL_Y = 1e-2
_ATOL_RSTD = 1e-4
_ATOL_LOGITS = 1e-2
_RTOL = 1e-2

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-p", "--platform",
        default="950",
        choices=_PLATFORMS,
        help="Platform tag for golden path",
    )
    parser.add_argument("--m", type=int, default=_DEFAULT_M, help="token rows B*S")
    parser.add_argument("--hidden", type=int, default=_DEFAULT_H, help="hidden size H")
    parser.add_argument("--vocab", type=int, default=_DEFAULT_V, help="vocab size V")
    parser.add_argument(
        "--write-golden",
        action="store_true",
        help="overwrite checked-in golden for -p instead of comparing",
    )
    parser.add_argument(
        "--device",
        default="npu",
        help="tensor device (cpu is enough for OpGraph export)",
    )
    return parser.parse_args()


def _first_diff(actual: bytes, expected: bytes) -> str:
    n = min(len(actual), len(expected))
    for i in range(n):
        if actual[i] != expected[i]:
            return f"first diff at offset {i}: actual=0x{actual[i]:02x} expected=0x{expected[i]:02x}"
    if len(actual) != len(expected):
        return f"length mismatch: actual={len(actual)} expected={len(expected)}"
    return "identical"


def _uses_runtime_addresses(device: str) -> bool:
    """Use real tensor addresses for an NPU launch."""
    return str(device).startswith("npu")


def _runtime_device_id(device: str) -> int:
    text = str(device)
    if ":" not in text:
        return 0
    return int(text.rsplit(":", 1)[1])


def build_lmhead_subgraph(device: str, m: int, hidden: int, vocab: int) -> ModelBuilder:
    dtype = torch.bfloat16
    # Use deterministic non-zero inputs so the NPU path exercises arithmetic
    # rather than only pointer wiring or masked zero values.
    torch.manual_seed(2026)
    mlp_out = (0.25 * torch.randn((m, hidden), dtype=dtype, device=device))
    residual = (0.25 * torch.randn((m, hidden), dtype=dtype, device=device))
    norm_w = (0.5 + 0.1 * torch.randn((hidden,), dtype=dtype, device=device))
    # Ascend StaticOpResult<3>: y, x, rstd (names + shapes from ops::)
    y_out = torch.empty((m, hidden), dtype=dtype, device=device)
    x_out = torch.empty((m, hidden), dtype=dtype, device=device)
    # add_rms_norm_compute stores rstd as float32; keep the CPU golden's
    # historical bf16 descriptor while using the correct dtype for NPU runs.
    runtime_addrs = _uses_runtime_addresses(device)
    rstd_dtype = torch.float32 if runtime_addrs else dtype
    rstd = torch.empty((m, 1), dtype=rstd_dtype, device=device)
    lm_w = (0.05 * torch.randn((vocab, hidden), dtype=dtype, device=device))
    logits = torch.empty((m, vocab), dtype=dtype, device=device)

    # The full vocabulary has more tiles than one native dependency list holds.
    builder = ModelBuilder(auto_declare=False, optimize_tile_graph=True)
    # Golden files use stable metadata; a real launch must pass valid device
    # pointers for every tensor placed in OpHandle.io[].
    def declare(tensor, name: str, pool: MemoryPool, sentinel: int = 0) -> None:
        if runtime_addrs:
            builder.declare_tensor(
                tensor, name, pool_hint=int(MemoryPool.External),
                external_addr=int(tensor.data_ptr()))
        else:
            builder.declare_tensor(
                tensor, name, pool_hint=int(pool), external_addr=sentinel)

    # Declaration order == wire tensor ids (must stay stable for Ascend docking).
    declare(mlp_out, "mlp_output", MemoryPool.Recyclable)
    declare(residual, "residual", MemoryPool.Recyclable)
    declare(norm_w, "norm.weight", MemoryPool.External,
            _NORM_WEIGHT_EXTERNAL_ADDR)
    declare(y_out, "y", MemoryPool.Recyclable)
    declare(x_out, "x", MemoryPool.Recyclable)
    declare(rstd, "rstd", MemoryPool.Recyclable)
    declare(lm_w, "lm_head.weight", MemoryPool.External,
            _LM_HEAD_WEIGHT_EXTERNAL_ADDR)
    declare(logits, "lm_head.out", MemoryPool.Recyclable)

    id0, id1 = builder.build_lm_head(
        mlp_out, residual, norm_w, lm_w, y_out, x_out, rstd, logits, ranks=1
    )
    assert (id0, id1) == (0, 1), f"op_id should be 0/1, got {id0}, {id1}"
    builder._lmhead_test_tensors = {
        "mlp_out": mlp_out,
        "residual": residual,
        "norm_w": norm_w,
        "y": y_out,
        "x": x_out,
        "rstd": rstd,
        "lm_w": lm_w,
        "logits": logits,
    }
    return builder


def check_opgraph(builder, m: int, hidden: int, vocab: int) -> None:
    """Structure of the exported OpGraph; needs no device.

    Called from test_tiling.py as well as from main(): this file needs an NPU
    for compile()/run(), so without that hook none of these assertions would
    ever run and they would rot unnoticed.
    """
    og = build_opgraph_from_graph(builder._graph)
    assert len(og.ops) == 2
    assert og.ops[0].type == "add_rms_norm"
    assert og.ops[1].type == "matmul_lmhead"
    assert len(og.ops[0].outputs) == 3, "add_rms_norm must export StaticOpResult<3>"
    assert og.ops[0].outputs[0] == og.ops[1].inputs[0], "matmul must consume y"
    assert [t.name for t in og.tensors] == [
        "mlp_output", "residual", "norm.weight", "y", "x", "rstd",
        "lm_head.weight", "lm_head.out",
    ]
    by_name = {t.name: t for t in og.tensors}
    assert by_name["mlp_output"].desc.shape == [m, hidden]
    assert by_name["y"].desc.shape == [m, hidden]
    assert by_name["x"].desc.shape == [m, hidden]
    assert by_name["rstd"].desc.shape == [m, 1]
    assert by_name["norm.weight"].desc.shape == [hidden]
    assert by_name["lm_head.weight"].desc.shape == [vocab, hidden]
    assert by_name["lm_head.out"].desc.shape == [m, vocab]
    for op in og.ops:
        for tid in op.outputs:
            assert og.tensors[tid].desc.shape, (
                f"empty desc.shape on {op.type} output tensor "
                f"'{og.tensors[tid].name}' (tiling dimExtents need shape)"
            )


def check_golden(builder, platform: str, write: bool = False) -> int:
    """Byte-compare (or refresh) the checked-in golden.  Also device-free."""
    golden_path = _EXPECTED_OPGRAPH[platform]
    fd, actual_path = tempfile.mkstemp(suffix="_lmhead_opgraph.bin")
    os.close(fd)
    try:
        builder.save_opgraph(actual_path, svg=False)
        with open(actual_path, "rb") as f:
            actual = f.read()
    finally:
        os.remove(actual_path)

    # Normalize only the two external weight addresses for a stable golden;
    # the file used by run() retains the real NPU pointers.
    normalized = deserialize_opgraph(actual)
    golden_meta = {
        "norm.weight": (MemoryPool.External, _NORM_WEIGHT_EXTERNAL_ADDR),
        "lm_head.weight": (MemoryPool.External, _LM_HEAD_WEIGHT_EXTERNAL_ADDR),
    }
    for tensor in normalized.tensors:
        pool, address = golden_meta.get(
            tensor.name, (MemoryPool.Recyclable, 0))
        tensor.desc.pool_hint = pool
        tensor.desc.external_addr = address
        if tensor.name == "rstd":
            tensor.desc.dtype = DType.BF16
    actual = serialize_opgraph(normalized)

    if write:
        with open(golden_path, "wb") as f:
            f.write(actual)
        print(f"[OK] wrote golden {golden_path} ({len(actual)} bytes)")
        return len(actual)
    if not os.path.isfile(golden_path):
        raise SystemExit(
            f"missing golden {golden_path}; re-run with --write-golden first")
    with open(golden_path, "rb") as f:
        expected = f.read()
    assert actual == expected, (
        f"OpGraph must match golden byte-for-byte ({platform}, "
        f"{golden_path}): {_first_diff(actual, expected)}")
    return len(actual)


def check_codegen(src: str, *, op_src=None) -> None:
    if op_src is None:
        op_src = src
    assert "if dispatch_type == 0:" in src and "elif dispatch_type == 1:" in src
    assert "add_rms_norm_compute(" in op_src
    assert "matmul_lmhead_compute(" in op_src


def check_precision(builder: ModelBuilder) -> None:
    """Compare NPU outputs with a PyTorch reference for the same tensors."""
    tensors = builder._lmhead_test_tensors
    mlp_out = tensors["mlp_out"]
    residual = tensors["residual"]
    norm_w = tensors["norm_w"]
    y = tensors["y"]
    x = tensors["x"]
    rstd = tensors["rstd"]
    lm_w = tensors["lm_w"]
    logits = tensors["logits"]

    x_fp32 = mlp_out.float() + residual.float()
    x_ref = x_fp32.to(torch.bfloat16)
    rstd_ref = 1.0 / torch.sqrt(
        (x_fp32 * x_fp32).mean(dim=-1, keepdim=True) + _RMS_EPS
    )
    y_ref = (x_fp32 * rstd_ref * norm_w.float().unsqueeze(0)).to(torch.bfloat16)
    logits_ref = torch.matmul(y_ref, lm_w.T)

    torch.testing.assert_close(x, x_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(y, y_ref, atol=_ATOL_Y, rtol=_RTOL)
    torch.testing.assert_close(rstd, rstd_ref, atol=_ATOL_RSTD, rtol=_RTOL)
    torch.testing.assert_close(logits, logits_ref, atol=_ATOL_LOGITS, rtol=_RTOL)
    print(
        f"[OK] NPU precision: x(exact), y(atol={_ATOL_Y}), "
        f"rstd(atol={_ATOL_RSTD}), logits(atol={_ATOL_LOGITS})"
    )


def dump_tilegraph(builder: ModelBuilder, platform: str) -> str:
    """Keep the resolved per-op tile split beside this diagnostic test."""
    path = os.path.join(_OPS_DIR, f"lmhead_tilegraph.{platform}.bin")
    builder.save_tilegraph(path)
    for op_id, resolved in sorted(builder.tiling_table().items()):
        op_type = builder._op_table[op_id].op_type
        print(f"[TILE] op_id={op_id} op_type={op_type} "
              f"tilecnt={resolved.tilecnt} "
              f"selection={resolved.selection}")
    print(f"[DEBUG] TileGraph dump: {path} (svg: {os.path.splitext(path)[0]}.svg)")
    return path


def main():
    args = parse_args()
    if _uses_runtime_addresses(args.device):
        torch.npu.set_device(_runtime_device_id(args.device))
    builder = build_lmhead_subgraph(args.device, args.m, args.hidden, args.vocab)
    check_opgraph(builder, args.m, args.hidden, args.vocab)
    print(f"[info] shapes M={args.m} H={args.hidden} V={args.vocab} "
          f"(Qwen3-30B-A3B defaults H=2048 V=151936)")
    print("[info] add_rms_norm outs: y[M,H], x[M,H], rstd[M,1]")

    size = check_golden(builder, args.platform, write=args.write_golden)
    if not args.write_golden:
        print(f"[OK] OpGraph byte-identical to golden for -p {args.platform} "
              f"({size} bytes)")

    dump_tilegraph(builder, args.platform)
    src, op_src = compile_exported(builder)
    check_codegen(src, op_src=op_src)
    print("[OK] blade codegen: op_id 0 -> add_rms_norm_compute, "
          "op_id 1 -> matmul_lmhead_compute")
    if _uses_runtime_addresses(args.device):
        device_id = _runtime_device_id(args.device)
        builder.run(device_id=device_id)
        check_precision(builder)
        builder.finalize()
    else:
        print("[SKIP] NPU launch: use --device npu for runtime address validation")


if __name__ == "__main__":
    main()
