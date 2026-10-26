"""Run after building exports and setting TRITON_ASCEND_EXPORT_DIR."""
import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
import triton_dist.language as dl
from triton_dist.tools.ascend_exports import load, link_options


@triton.jit
def add_caller(X, Y, Z, N, OP: tl.constexpr):
    dl.ascend.extern_call_prebuilt_ta(OP, [X, Y, Z, N, tl.program_id(0)])


@triton.jit
def mixed_caller(A, B, C, OP: tl.constexpr):
    dl.ascend.extern_call_prebuilt_ta(OP, [A, B, C, tl.program_id(0)])


def main():
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    add = load("vector_add")
    mixed = load("mixed_exp")
    torch.manual_seed(0)
    x = torch.randn(65537).npu()
    y = torch.randn(65537).npu()
    z = torch.empty_like(x)
    add_caller[(triton.cdiv(x.numel(), 256),)](x, y, z, x.numel(), add, **link_options(add))
    torch.testing.assert_close(z.cpu(), x.cpu() + y.cpu(), rtol=0, atol=0)
    print("PASS: vector tail", flush=True)
    a = (0.1 * torch.randn(257, 16, 16)).half()
    b = (0.1 * torch.randn_like(a)).half()
    c = torch.empty((257, 16, 16), device="npu")
    mixed_caller[(257,)](a.npu(), b.npu(), c, mixed, **link_options(mixed))
    torch.testing.assert_close(c.cpu(), torch.exp(a.float() @ b.float()), rtol=1e-3, atol=1e-4)
    print("PASS: vector and mixed exports through the public API")


if __name__ == "__main__":
    main()
