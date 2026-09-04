# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Model X: minimal single-layer LMHead reference (add_rms_norm + matmul_lmhead).
#
# Pure PyTorch CPU implementation that produces expected outputs (y, x, rstd,
# logits) for the same compute subgraph that the blade ModelBuilder.build_lm_head
# registers. The generated .pt file is the single source of truth shared by the
# NPU validation test (test_model_x_npu.py): both sides load the same fixed
# inputs and weights, so any output difference isolates to the NPU kernel.
#
# Numerical semantics (must match the NPU kernels exactly):
#   add_rms_norm:
#     - residual add in fp32, then ROUND to bf16 before norm reads it
#     - mean = sum(x^2) / N            (biased; not N-1)
#     - rstd = 1 / sqrt(mean + eps)    (eps inside sqrt; stored as float32)
#     - y = (x.fp32 * rstd * gamma).to(bf16)
#   matmul_lmhead:
#     - logits = a @ weight            (fp32 accumulate, bf16 output)
#     - weight layout [H, V]           (NOT nn.Linear's [V, H]; no transpose)
#
# Output shapes (match Ascend ops::add_rms_norm StaticOpResult<3>):
#   mlp_output[M,H]  residual[M,H]  norm_weight[H]
#     -> y[M,H](bf16)  x[M,H](bf16)  rstd[M,1](float32)
#   lm_head_weight[H,V]
#     -> logits[M,V](bf16)
#
# Run:
#   python -m triton_dist.mega_kernel_ascend.test.models.model_x
#   python -m triton_dist.mega_kernel_ascend.test.models.model_x --out /tmp/model_x_expected.pt
import argparse

import torch

RMS_EPS = 1e-6

# Default shape preset. M=128 / H=256 matches the add_rms_norm test shape; V=256
# is a small vocab size sufficient for end-to-end LMHead validation.
_PRESETS = {
    "default": {"m": 128, "hidden": 256, "vocab": 256},
}


def add_rms_norm(x1: torch.Tensor, x2: torch.Tensor, gamma: torch.Tensor,
                 eps: float = RMS_EPS):
    """Fused residual-add + RMSNorm.

    Returns (y, x, rstd) where:
      y    = rms_norm(x1 + x2)           [M, H] bf16
      x    = (x1 + x2) rounded to bf16   [M, H] bf16
      rstd = 1 / sqrt(mean(x^2) + eps)   [M, 1] float32

    The residual add result is rounded to bf16 BEFORE the norm reads it,
    matching the NPU kernel's compute path.
    """
    x = (x1.to(torch.float32) + x2.to(torch.float32)).to(torch.bfloat16)
    x_fp32 = x.to(torch.float32)
    mean_sq = (x_fp32 * x_fp32).mean(dim=-1, keepdim=True)
    rstd = 1.0 / torch.sqrt(mean_sq + eps)
    y = (x_fp32 * rstd * gamma.to(torch.float32).unsqueeze(0)).to(torch.bfloat16)
    return y, x, rstd


def matmul_lmhead(a: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """LM head matmul: logits = a @ weight.

    Weight layout is [H, V] (input, output), NOT nn.Linear's [V, H].
    Accumulation in fp32, output cast to bf16 -- matches the NPU kernel's
    tl.dot accumulate path.
    """
    return (a.to(torch.float32) @ weight.to(torch.float32)).to(torch.bfloat16)


class ModelX:
    """Single-layer LMHead model: add_rms_norm -> matmul_lmhead."""

    def __init__(self, hidden: int, vocab: int, dtype=torch.bfloat16,
                 eps: float = RMS_EPS):
        self.hidden = hidden
        self.vocab = vocab
        self.dtype = dtype
        self.eps = eps
        self.norm_weight = (torch.randn(hidden, dtype=dtype) * 0.1)
        self.lm_head_weight = (torch.randn(hidden, vocab, dtype=dtype) * 0.02)

    def __call__(self, mlp_output: torch.Tensor, residual: torch.Tensor):
        y, x, rstd = add_rms_norm(mlp_output, residual, self.norm_weight, self.eps)
        logits = matmul_lmhead(y, self.lm_head_weight)
        return {"y": y, "x": x, "rstd": rstd, "logits": logits}


def load_expected(path: str) -> dict:
    """Load the fixed weight + expected output file written by ``main(--out)``.

    This is the bridge for CPU-vs-NPU validation: generate the .pt once on a
    CPU machine (fixed seed for reproducibility), then the NPU test loads it,
    moves inputs/weights to NPU, runs the megakernel, and compares outputs
    against the CPU-expected values stored here.

    Keys: mlp_output, residual, norm_weight, lm_head_weight (inputs/weights);
          y, x, rstd, logits (CPU expected outputs);
          eps, m, hidden, vocab (metadata).
    """
    return torch.load(path)


def parse_args():
    p = argparse.ArgumentParser(description="Model X: LMHead layer CPU reference")
    p.add_argument("--preset", choices=sorted(_PRESETS), default="default",
                   help="shape preset (default: M=128 H=256 V=256)")
    p.add_argument("--m", type=int, default=None, help="token rows M; overrides preset")
    p.add_argument("--hidden", type=int, default=None, help="hidden size H; overrides preset")
    p.add_argument("--vocab", type=int, default=None, help="vocab size V; overrides preset")
    p.add_argument("--seed", type=int, default=0, help="random seed for reproducibility")
    p.add_argument("--out", default=None,
                   help="write fixed weight + expected outputs to .pt file")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    cfg = dict(_PRESETS[args.preset])
    if args.m is not None:
        cfg["m"] = args.m
    if args.hidden is not None:
        cfg["hidden"] = args.hidden
    if args.vocab is not None:
        cfg["vocab"] = args.vocab
    M, H, V = cfg["m"], cfg["hidden"], cfg["vocab"]

    model = ModelX(H, V, dtype=torch.bfloat16, eps=RMS_EPS)
    mlp_output = (torch.randn(M, H, dtype=torch.bfloat16) * 0.1)
    residual = (torch.randn(M, H, dtype=torch.bfloat16) * 0.1)

    out = model(mlp_output, residual)

    print(f"[info] ModelX  preset={args.preset} M={M} H={H} V={V} dtype=bfloat16 eps={RMS_EPS}")
    print(f"  mlp_output {tuple(mlp_output.shape)} + residual {tuple(residual.shape)}")
    print(f"  -> y {tuple(out['y'].shape)}  x {tuple(out['x'].shape)}  "
          f"rstd {tuple(out['rstd'].shape)}")
    print(f"  lm_head_weight {tuple(model.lm_head_weight.shape)} "
          f"-> logits {tuple(out['logits'].shape)}")
    print(f"[expected] logits[0,:8] = {[round(v, 4) for v in out['logits'][0, :8].tolist()]}")
    print(f"[expected] y[0,:8]      = {[round(v, 4) for v in out['y'][0, :8].tolist()]}")
    print(f"[expected] rstd[:,0]    = {[round(v, 6) for v in out['rstd'][:, 0].tolist()]}")

    if args.out:
        torch.save({
            "mlp_output": mlp_output, "residual": residual,
            "norm_weight": model.norm_weight, "lm_head_weight": model.lm_head_weight,
            "y": out["y"], "x": out["x"], "rstd": out["rstd"], "logits": out["logits"],
            "eps": RMS_EPS, "m": M, "hidden": H, "vocab": V,
        }, args.out)
        print(f"[OK] wrote fixed weight + expected outputs -> {args.out}")
        print(f"     load on NPU via: from triton_dist.mega_kernel_ascend.test.models.model_x import load_expected")
        print(f"     d = load_expected({args.out!r})")


if __name__ == "__main__":
    main()
