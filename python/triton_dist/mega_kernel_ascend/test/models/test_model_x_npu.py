# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# NPU validation of model X (LMHead layer): load the fixed weight + expected
# output .pt produced by model_x.py, run the megakernel on NPU, and compare
# NPU outputs against the CPU-expected values.
#
# The .pt file is generated once on a CPU machine (fixed seed, reproducible)
# and shared between CPU and NPU sides so both see identical inputs/weights.
#
# Prerequisites (on the NPU server):
#   source /usr/local/Ascend/ascend-toolkit/set_env.sh
#   python -c "import ascendmk_rt"               # Blade runtime
#   ls $MEGA_KERNEL_HOME/libprint_callback.so    # callback library
#
# Generate the .pt (on a CPU machine):
#   python -m triton_dist.mega_kernel_ascend.test.models.model_x --out /tmp/model_x_expected.pt
#
# Run (on NPU):
#   # Validate add_rms_norm only
#   python -m triton_dist.mega_kernel_ascend.test.models.test_model_x_npu --pt /tmp/model_x_expected.pt --stage add_rms_norm
#   # Validate full model (add_rms_norm + matmul_lmhead)
#   python -m triton_dist.mega_kernel_ascend.test.models.test_model_x_npu --pt /tmp/model_x_expected.pt --stage full
import argparse
import os

import torch
import triton
from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.test.models.model_x import load_expected

# Numerical tolerances for NPU-vs-CPU comparison.
# - x: exact match (bf16 add is deterministic on both sides)
# - y, rstd: loose because NPU tiled fp32 reduction order differs from CPU
# - logits: loose because NPU tiled K-loop accumulation differs from CPU
ATOL_Y = 1e-2
ATOL_X = 0.0
ATOL_RSTD = 1e-4
ATOL_LOGITS = 1e-2
RTOL = 1e-2


def parse_args():
    p = argparse.ArgumentParser(description="Model X NPU validation vs CPU expected")
    p.add_argument("--pt", required=True, help="path to model_x_expected.pt")
    p.add_argument("--stage", choices=["add_rms_norm", "full"], default="full",
                   help="add_rms_norm: validate op0 only; full: validate op0 + op1")
    p.add_argument("--device", type=int, default=0, help="NPU device id")
    p.add_argument("--block-dim", type=int, default=24, help="megakernel block dimension")
    p.add_argument("--codegen-only", action="store_true",
                   help="generate megakernel source without compiling (debugging)")
    return p.parse_args()


def main():
    args = parse_args()
    os.environ.setdefault("TRITON_MEGAKERNEL", "1")
    torch.npu.set_device(args.device)

    d = load_expected(args.pt)
    print(f"[info] loaded .pt: M={d['m']} H={d['hidden']} V={d['vocab']} eps={d['eps']}")
    print(f"[info] rstd dtype={d['rstd'].dtype} (must be float32)")

    # Triton intermediate allocator on NPU.
    def alloc_fn(size, alignment, stream):
        return torch.empty(size, device="npu", dtype=torch.int8)
    triton.set_allocator(alloc_fn)

    # Inputs/weights -> NPU. Output tensors are empty; the kernel fills them.
    x1 = d["mlp_output"].to("npu")
    x2 = d["residual"].to("npu")
    gamma = d["norm_weight"].to("npu")
    y = torch.empty_like(d["y"], device="npu")
    x = torch.empty_like(d["x"], device="npu")
    rstd = torch.empty_like(d["rstd"], device="npu")   # float32

    builder = ModelBuilder()
    builder.make_add_rms_norm(x1, x2, gamma, y, x, rstd, rms_eps=d["eps"])

    logits = None
    if args.stage == "full":
        lm_w = d["lm_head_weight"].to("npu")
        logits = torch.empty_like(d["logits"], device="npu")
        # y (add_rms_norm output[0]) feeds matmul_lmhead as input a.
        builder.make_matmul_lmhead(y, lm_w, logits)

    if args.codegen_only:
        src = builder._code_generator.generate_code(builder._op_table)
        print("[codegen-only] generated megakernel source:")
        print(src)
        print(f"[codegen-only] {len(builder._op_table)} op(s) registered, source length={len(src)}")
        return

    src, _ = compile_exported(builder)
    print("[DEBUG] generated megakernel src:")
    print(src)
    builder.run(block_dim=args.block_dim, device_id=args.device)

    # Compare NPU actual vs CPU expected.
    torch.testing.assert_close(y.cpu(), d["y"], atol=ATOL_Y, rtol=RTOL)
    torch.testing.assert_close(x.cpu(), d["x"], atol=ATOL_X, rtol=0.0)
    torch.testing.assert_close(rstd.cpu(), d["rstd"], atol=ATOL_RSTD, rtol=RTOL)
    print(f"[OK] add_rms_norm: y(atol={ATOL_Y}) / x(exact) / rstd(atol={ATOL_RSTD}) match CPU expected")

    if args.stage == "full":
        torch.testing.assert_close(logits.cpu(), d["logits"], atol=ATOL_LOGITS, rtol=RTOL)
        print(f"[OK] matmul_lmhead: logits(atol={ATOL_LOGITS}) match CPU expected")
    print(f"[DONE] model X stage={args.stage} validated on NPU")
    # Force exit to skip Python cleanup, which can hang on NPU context teardown.
    os._exit(0)


if __name__ == "__main__":
    main()
