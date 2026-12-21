# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Run the production UB epilogue without a Cube kernel or MegaKernel Session.

The probe extracts the two SIMD scopes from the new kernel's AST. It therefore
executes the production arithmetic, while an independent CPU oracle checks MX32
bytes. No source or helper from the older fused grouped-matmul kernel is used.
"""
import argparse
import ast
import copy
import importlib.util
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch


SOURCE = Path(__file__).resolve().parents[2] / "kernels" / "grouped_matmul_gateup_swiglu_ub_w4a8.py"


def quant_reference(values):
    """Derive OCP scale with log2 in FP64, independently of device bit reduction."""
    groups = values.double().reshape(values.shape[0], -1, 32)
    finite = torch.isfinite(groups).all(-1)
    maximum = torch.where(torch.isfinite(groups), groups.abs(), 0).amax(-1)
    # BF16 subnormals have a zero exponent field and use the zero inverse.
    normal = maximum >= 2.0 ** -126
    power = torch.floor(torch.log2(maximum.clamp_min(2.0 ** -126))).long()
    encoded = (power + 127 - 8).clamp_min(0)
    inverse = torch.ldexp(torch.ones_like(maximum), (127 - encoded).int())
    inverse = torch.where(normal, inverse, 0)
    scaled = (groups * inverse[..., None]).bfloat16().float()
    quantized = scaled.clamp(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    quantized = torch.where(finite[..., None], quantized, 0x7f)
    encoded = torch.where(finite, encoded, 255).to(torch.uint8)
    return quantized.reshape(values.shape), encoded


def make_probe(directory):
    """Use the actual SIMD blocks; only GM load/store scaffolding is synthetic."""
    production = ast.parse(SOURCE.read_text())
    stages = []
    for node in ast.walk(production):
        if isinstance(node, ast.With):
            assigned = {child.id for child in ast.walk(node)
                        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store)}
            if "gate_register" in assigned or "magnitude_bits" in assigned:
                # Only the leaf SIMD scope, not its enclosing vector scopes.
                call = node.items[0].context_expr
                if isinstance(call, ast.Call) and ast.unparse(call.func) == "tla.scope.simd":
                    stages.append(copy.deepcopy(node))
    stages.sort(key=lambda node: node.lineno)
    if len(stages) != 2:
        raise AssertionError("Expected the production activation and MX32 SIMD scopes")
    module = ast.parse('''
import triton.language as tl
import triton.language.extra.tla as tla
from triton.language.extra.tla.sync import PIPE, set_flag, wait_flag

@tla.jit
def probe(g, u, o, q, s, WIDTH: tla.constexpr, ACTIVATE: tla.constexpr):
    with tla.scope.vector():
        row = tla.program_id(0).to(tl.int64)
        ep_cols = WIDTH
        BN: tla.constexpr = WIDTH
        SCALE_STRIDE: tla.constexpr = 32
        gate = tla.alloc((WIDTH,), tl.bfloat16, space="ub")
        up = tla.alloc((WIDTH,), tl.bfloat16, space="ub")
        origin = tla.alloc((WIDTH,), tl.bfloat16, space="ub")
        quant = tla.alloc((WIDTH,), tl.float8e4nv, space="ub")
        scales = tla.alloc((32,), tl.uint8, space="ub")
        if ACTIVATE:
            tla.load_gm_to_ub(tla.view(g + row * WIDTH, (WIDTH,)), gate)
            tla.load_gm_to_ub(tla.view(u + row * WIDTH, (WIDTH,)), up)
        else:
            tla.load_gm_to_ub(tla.view(g + row * WIDTH, (WIDTH,)), origin)
        set_flag(PIPE.MTE2, PIPE.V, 0)
        wait_flag(PIPE.MTE2, PIPE.V, 0)
        if ACTIVATE:
            pass
        pass
        set_flag(PIPE.V, PIPE.MTE3, 0)
        wait_flag(PIPE.V, PIPE.MTE3, 0)
        tla.store_ub_to_gm(origin, tla.view(o + row * WIDTH, (WIDTH,)))
        tla.store_ub_to_gm(quant, tla.view(q + row * WIDTH, (WIDTH,)))
        tla.store_ub_to_gm(tla.subview(scales, (0,), (WIDTH // 32,)),
                           tla.view(s + row * (WIDTH // 32), (WIDTH // 32,)))
        tla.sync.barrier(PIPE.ALL)
''')
    vector_scope = module.body[-1].body[0]
    activation = next(node for node in vector_scope.body
                      if isinstance(node, ast.If) and len(node.body) == 1 and isinstance(node.body[0], ast.Pass))
    activation.body = [stages[0]]
    placeholder = next(i for i, node in enumerate(vector_scope.body) if isinstance(node, ast.Pass))
    vector_scope.body[placeholder] = stages[1]
    filename = Path(directory) / "gateup_ub_epilogue_probe.py"
    filename.write_text(ast.unparse(ast.fix_missing_locations(module)))
    spec = importlib.util.spec_from_file_location("gateup_ub_epilogue_probe", filename)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = loaded
    spec.loader.exec_module(loaded)
    return loaded.probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--width", type=int, choices=(64, 128, 256, 512), default=128)
    args = parser.parse_args()
    import torch_npu  # noqa: F401
    os.environ.pop("TRITON_MEGAKERNEL", None)
    torch.npu.set_device(args.device)
    torch.manual_seed(2026)
    width = args.width
    values = torch.randn(7, width).bfloat16()
    values[0].zero_()
    values[1, :32] = 1.0
    values[1, 32:64] = 256.0
    values[2].fill_(torch.finfo(torch.bfloat16).max)
    values[3].fill_(-torch.finfo(torch.bfloat16).smallest_normal / 128)
    values[4, 0] = float("nan")
    values[4, 32] = float("inf")
    values[5, :32] = -2.0 ** -120
    values[5, 32:64] = 2.0 ** 120
    up = torch.randn_like(values)
    gate = torch.randn_like(values)
    gate[0, 0], up[0, 0] = 0.0341796875, -0.10205078125
    # Captured from the native/TLA M16 comparison at routed row 913, col 104.
    gate[0, 1], up[0, 1] = 0.0, -2.21875
    gate[0, 2], up[0, 2] = -0.0, 2.21875
    gate[1].zero_()
    with TemporaryDirectory(prefix="gateup-ub-epilogue-") as folder:
        probe = make_probe(folder)
        for activate in (False, True):
            input_cpu = gate if activate else values
            a, b = (t.to(f"npu:{args.device}") for t in (input_cpu, up))
            origin = torch.empty_like(a)
            # Byte guards exercise the packed vector stores at row boundaries.
            q_storage = torch.full((7 * width + 128,), 0x5a, dtype=torch.uint8, device=a.device)
            quant = q_storage[64:-64].view(torch.float8_e4m3fn).reshape(7, width)
            scales = torch.empty(7, width // 32, dtype=torch.uint8, device=a.device)
            probe[(7,)](a, b, origin, quant, scales, WIDTH=width, ACTIVATE=activate,
                        disable_hivm_auto_inject_sync=True)
            torch.npu.synchronize()
            actual = origin.cpu()
            if activate:
                assert actual[0, 0].item() == -0.00177001953125, "Captured native rounding regression"
                assert actual[0, 1].view(torch.int16).item() == 0, "Captured +0 gate / negative up must produce +0 BF16"
                assert actual[0, 2].view(torch.int16).item() == 0, "Negative-zero gate must produce +0 BF16"
                assert quant.cpu().view(torch.uint8)[0, 1:3].tolist() == [0, 0], "Captured zeros must quantize to byte 0x00"
                zeros = actual[1].view(torch.int16)
                assert bool((zeros == 0).all()), "Rounded zeros must be positive"
                expected = (gate.double() / (1 + torch.exp(-gate.double())) * up.double()).bfloat16()
                torch.testing.assert_close(actual, expected, atol=0, rtol=0.008)
            else:
                assert torch.equal(actual.view(torch.uint8), input_cpu.view(torch.uint8))
            expected_q, expected_s = quant_reference(actual)
            actual_q, actual_s = quant.cpu().view(torch.uint8), scales.cpu()
            bad = (actual_q != expected_q).nonzero()
            for row, col in bad[:8].tolist():
                print(f"[DIFF] row={row} col={col} value={actual[row, col].item()} "
                      f"q={actual_q[row, col].item()}/{expected_q[row, col].item()} "
                      f"scale={actual_s[row, col // 32].item()}/{expected_s[row, col // 32].item()}", flush=True)
            assert not len(bad), f"MX32 quantized bytes differ: {len(bad)} elements"
            assert torch.equal(actual_s, expected_s), "MX32 scale bytes differ"
            assert bool((q_storage[:64].cpu() == 0x5a).all() and (q_storage[-64:].cpu() == 0x5a).all())
            print(f"[PASS] {'SwiGLU + MX32' if activate else 'MX32 special values'}: width={width}", flush=True)


if __name__ == "__main__":
    main()
