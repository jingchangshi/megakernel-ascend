"""A5 API checks after building examples/exports.py; use an idle NPU."""
import faulthandler
import torch
import torch_npu  # noqa: F401
import triton
import triton.language as tl
import triton_dist.language as dl
from triton_dist.tools.ascend_exports import load, link_options


@triton.jit
def combined(A, B, C, X, Y, Z, MIX: tl.constexpr, ADD: tl.constexpr, BIND: tl.constexpr):
    dl.ascend.extern_call_prebuilt_ta(MIX, [A, B, C, 0])
    dl.ascend.extern_call_prebuilt_ta(ADD, [X, Y, Z, 256, 0], bind_sub_block=BIND)


def main():
    faulthandler.enable()
    faulthandler.dump_traceback_later(90, repeat=True)
    torch.set_num_threads(4)
    torch.npu.set_device(0)
    add, mix = load("vector_add"), load("mixed_exp")
    a = (0.1 * torch.randn(16, 16)).half()
    b = (0.1 * torch.randn(16, 16)).half()
    x, y = torch.randn(256), torch.randn(256)
    ad, bd, xd, yd = a.npu(), b.npu(), x.npu(), y.npu()
    c, z = torch.empty((16, 16), device="npu"), torch.empty((256,), device="npu")
    for bind in (-1, 0, 1):
        print(f"RUN bind_sub_block={bind}", flush=True)
        c.fill_(float("nan"))
        z.fill_(float("nan"))
        compiled = combined[(1,)](ad, bd, c, xd, yd, z, mix, add, bind, **link_options(mix, add))
        torch.npu.synchronize()
        torch.testing.assert_close(c.cpu(), torch.exp(a.float() @ b.float()), rtol=1e-3, atol=1e-4)
        torch.testing.assert_close(z.cpu(), x + y, rtol=0, atol=0)
        assert "already_sub_block_bound" in compiled.asm["ttir"]
        print(f"PASS bind_sub_block={bind}", flush=True)

    faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
