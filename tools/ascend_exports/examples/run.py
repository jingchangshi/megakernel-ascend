"""Compile standalone TA functions and call them from TD kernels."""

import argparse
from pathlib import Path
import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
import triton.language.extra.cann.extension as al
import triton_dist.language as dl
from triton.compiler import ASTSource
from triton_dist.language.extra.ascend.device_export import DeviceFunction
from kernels import vector_add, mixed_exp


@triton.jit
def add_caller(X, Y, Z, N, OP: tl.constexpr):
    dl.ascend.mk_dispatch_arm_call(OP, [X, Y, Z, N, tl.program_id(0)])
    tl.debug_barrier()


@triton.jit
def mixed_caller(A, B, C, OP: tl.constexpr):
    dl.ascend.mk_dispatch_arm_call(OP, [A, B, C, tl.program_id(0)])
    tl.debug_barrier()
    # Join both cores before another program reuses the mixed function's buffers.
    with al.scope(core_mode="vector"):
        al.sync_block_set("vector", "cube", 15, al.PIPE.PIPE_S, al.PIPE.PIPE_S)
        al.sync_block_wait("cube", "vector", 14, al.PIPE.PIPE_S, al.PIPE.PIPE_S)
    with al.scope(core_mode="cube"):
        al.sync_block_wait("vector", "cube", 15, al.PIPE.PIPE_S, al.PIPE.PIPE_S)
        al.sync_block_set("cube", "vector", 14, al.PIPE.PIPE_S, al.PIPE.PIPE_S)


@triton.jit
def combined_caller(A, B, C, X, Y, Z, MIX: tl.constexpr, ADD: tl.constexpr,
                    BIND: tl.constexpr):
    mixed_caller(A, B, C, MIX)
    dl.ascend.mk_dispatch_arm_call(ADD, [X, Y, Z, 256, 0], bind_sub_block=BIND)
    tl.debug_barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("build/standalone_ops"))
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    torch.manual_seed(0)
    target = triton.runtime.driver.active.get_current_target()
    functions = []
    for fn, signature, core, block, options in (
        (vector_add, {"X": "u64", "Y": "u64", "Z": "u64", "N": "i32", "tile_id": "i32"},
         "aiv", 256, {"num_stages": 1}),
        (mixed_exp, {"A": "u64", "B": "u64", "C": "u64", "tile_id": "i32"}, "mix", 16, {}),
    ):
        library = triton.compile(
            ASTSource(fn, signature, {"BLOCK": block}), target=target,
            options={**options, "emit": "obj", "output_file": str(args.output_dir / f"{fn.__name__}.o")},
        )
        functions.append(DeviceFunction(library, core, target.arch))
    add, mixed = functions
    for n in (1, 255, 256, 257, 513, 65537):
        x, y = torch.randn(n, device="npu"), torch.randn(n, device="npu")
        z = torch.empty_like(x)
        add_caller[(triton.cdiv(n, 256),)](x, y, z, n, add)
        torch.testing.assert_close(z.cpu(), (x + y).cpu(), rtol=0, atol=0)
    a = (0.1 * torch.randn(65, 16, 16)).half()
    b = (0.1 * torch.randn_like(a)).half()
    c = torch.empty((65, 16, 16), device="npu")
    mixed_caller[(65,)](a.npu(), b.npu(), c, mixed, disable_auto_inject_block_sync=True)
    torch.testing.assert_close(c.cpu(), torch.exp(a.float() @ b.float()), rtol=1e-3, atol=1e-4)
    x, y = torch.randn(256, device="npu"), torch.randn(256, device="npu")
    z = torch.empty_like(x)
    for bind in (-1, 0, 1):
        z.fill_(float("nan"))
        combined_caller[(1,)](a.npu(), b.npu(), c, x, y, z, mixed, add, bind,
                              disable_auto_inject_block_sync=True)
        torch.testing.assert_close(c[0].cpu(), torch.exp(a[0].float() @ b[0].float()), rtol=1e-3, atol=1e-4)
        torch.testing.assert_close(z.cpu(), (x + y).cpu(), rtol=0, atol=0)
    print("PASS: custom calls, vector tails, MIX, subblocks -1/0/1", flush=True)


if __name__ == "__main__":
    main()
