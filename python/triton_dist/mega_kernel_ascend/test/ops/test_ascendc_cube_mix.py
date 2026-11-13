# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Blade megakernel AscendC-route cube/mix tests (matmul family + fused
# attention + W4A8 grouped): one pytest test function per op.
#
# ISOLATION CONTRACT: consecutive ModelBuilders in one process are NOT
# supported yet (device-global state), so run ONE test per pytest
# invocation:
#   pytest test_ascendc_cube_mix.py::test_matmul
#
# Each test's input contract is transcribed from the vendor harness
# (megakernel examples/operators/<op>/<op>.cpp) -- see the per-test
# docstrings for shapes/dtypes/references/tolerances.

import math
import os

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder

# Tiling-struct packed sizes (must stay in sync with the contracts in
# models_blade/tiling/ops/ascendc/_contracts.py).
_SPECS = {
    "ascendc_matmul_mxfp8.rows": 40,
    "ascendc_matmulA5.rows": 40,
    "ascendc_matmul_lmheadA5.rows": 40,
    "ascendc_matmulA5_f32_bf16.rows": 40,
    "ascendc_matmulA5_fp8_transB.rows": 40,
    "ascendc_matmul_transpose.rows": 32,
    "tiled_grouped_matmul_down_w4a8.rows": 40,
    "tiled_grouped_matmul_gateup_swiglu_w4a8.rows": 240,
    "ascendc_matmul_rope.rows": 32,
    "ascendc_kv_quant_sparse_flash_attention.rows": 176,
    "ascendc_quant_lightning_indexer.rows": 32904,
}


def npu(device_id=0):
    torch.npu.set_device(device_id)
    return device_id


def _run(builder, compute, tag):
    builder.compile()
    assert compute in builder._dsl_src
    print(f"[OK] {tag} codegen+tiling_data registered")
    return builder


# ─── e8m0 / MX-FP8 helpers ─────────────────────────────────────────────────
# e8m0 tensors are carried as uint8 scale CODES; view them as
# float8_e8m0fnu only when handing them to the op.

def e8m0_view(codes):
    """uint8 e8m0 codes -> the e8m0 tensor to pass to the builder."""
    return codes.view(torch.float8_e8m0fnu)


def e8m0_scale(codes):
    """uint8 e8m0 codes -> float scale per element (2^(code-127))."""
    return torch.exp2(codes.to(torch.float32) - 127.0)


def mx_quant(x, emax=8, group=32):
    """Per-row (last dim) 32-block MX quantization, vendor formula:
    exp = floor(log2(amax)) - emax clamped to [-127,127] (0 if amax < 1e-12);
    scale = 2^exp; payload = nearest e4m3 of x/scale CLAMPED to +-448
    (torch's .to(float8_e4m3fn) maps >448 to NaN 0x7F, not saturation --
    vendor gen_data clamps before the snap, and so do the green tests).
    Returns (x_q float8_e4m3fn, codes uint8 [..., blocks])."""
    pad = (-x.shape[-1]) % group
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    blocks = x.view(*x.shape[:-1], -1, group)
    amax = blocks.abs().amax(dim=-1)
    exp = torch.where(
        amax > 1e-12,
        (torch.floor(torch.log2(amax.clamp_min(1e-30))) - emax).clamp(-127, 127),
        torch.zeros_like(amax),
    ).to(torch.int64)
    codes = (exp + 127).to(torch.uint8)
    scale = torch.exp2(exp.to(torch.float32))
    x_q = (blocks / scale.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    x_q = x_q.view(*x.shape)
    if pad:
        x_q = x_q[..., :-pad]
    return x_q, codes


def mx_dequant(x_q, codes, group=32):
    """Inverse of mx_quant: [..., K] payload + [..., K/group] codes ->
    dequantized [..., K] float tensor."""
    n_blocks = codes.shape[-1]
    K = x_q.shape[-1]
    pad = n_blocks * group - K
    if pad:
        x_q = torch.nn.functional.pad(x_q, (0, pad))  # fp8 zero byte = +0.0
    scale = e8m0_scale(codes).unsqueeze(-1).expand(*codes.shape, group)
    deq = (x_q.to(torch.float32).view(*x_q.shape[:-1], n_blocks, group)
           * scale)
    return deq.reshape(*deq.shape[:-2], -1)[..., :K]


# ─── W4 (FP4-E2M1) Weight4BitnZ helpers ────────────────────────────────────
# LUT index: bit3 sign, [0..7]=+{0,.5,1,1.5,2,3,4,6}, [8..15]=-{...}.
_E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def _bad_ranges(col_rate):
    """Contiguous ranges of columns whose mismatch rate exceeds 50%."""
    flags = (col_rate > 0.5).tolist()
    ranges, start = [], None
    for i, f in enumerate(flags):
        if f and start is None:
            start = i
        if not f and start is not None:
            ranges.append((start, i - 1))
            start = None
    if start is not None:
        ranges.append((start, len(flags) - 1))
    return ranges


def quant_w4_nz(w):
    """Quantize float weights [G, N, K] to the Weight4BitnZ convention.

    Physical bytes: flat [G, K/32, N/16, 16, 16] rows (g -> k_blk -> n_blk ->
    n_inner), 32 k-nibbles per row packed 2-per-byte (even k low nibble).
    Scales: per (g, n, 32-k-block), e8m0 codes [G, N, K/32].

    The torch tensor handed to the builder over-allocates the last dim to 32
    bytes so the tiling derives K = dim1*dim4 (the vendor decouples these via
    input_shape_overrides; the kernel reads only the first half -- it derives
    K_blk = K/32 from the tiling scalar K).

    Returns (w_tensor [G, K/32, N/16, 16, 32] uint8, scale_codes [G, N, K/32]
    uint8, w_deq [G, N, K] float32 -- the dequantized reference)."""
    dev = w.device
    G, N, K = w.shape
    k_blk, n_blk = K // 32, (N + 15) // 16
    n_pad, k_pad = n_blk * 16, k_blk * 32

    wp = torch.nn.functional.pad(w, (0, k_pad - K, 0, n_pad - N))
    blocks = wp.view(G, n_pad, k_blk, 32)
    amax = blocks.abs().amax(dim=-1)                        # [G, n_pad, k_blk]
    exp = torch.where(
        amax > 1e-12,
        (torch.floor(torch.log2(amax.clamp_min(1e-30))) - 2).clamp(-127, 127),
        torch.zeros_like(amax, dtype=torch.float32),
    ).to(torch.int64)
    codes = (exp + 127).to(torch.uint8)                     # [G, n_pad, k_blk]
    scale = torch.exp2(exp.to(torch.float32))
    scaled = (blocks / scale.unsqueeze(-1)).clamp(-6.0, 6.0)
    # nearest LUT value, ties -> lowest index (vendor argmin semantics)
    lut = _E2M1_LUT.to(dev)
    idx = (scaled.unsqueeze(-1) - lut.view(1, 1, 1, 1, 16)).abs().argmin(dim=-1)
    idx = idx.to(torch.uint8)                               # [G, n_pad, k_blk, 32]

    # dequantized reference straight from the quantization side
    w_deq = (torch.take(lut, idx.long()).to(torch.float32)
             * scale.unsqueeze(-1)).view(G, n_pad, k_pad)[..., :K]

    # nZ fractal: [G, n_pad, k_blk, 32] -> [G, k_blk, n_blk, 16, 32 nibbles]
    nib = idx.view(G, n_blk, 16, k_blk, 32).permute(0, 3, 1, 2, 4)
    nib = nib.reshape(G, k_blk, n_blk, 16, 16, 2)           # [.., byte, lo/hi]
    flat = (nib[..., 0] | (nib[..., 1] << 4)).reshape(-1)   # even k low nibble

    w_tensor = torch.zeros(G, k_blk, n_blk, 16, 32, dtype=torch.uint8, device=dev)
    w_tensor.view(-1)[: flat.numel()] = flat
    return w_tensor, codes[:, :N], w_deq


# ════════════════════════════════════════════════════════════════════════════
# Tests (one ModelBuilder each; see the isolation contract at the top)
# ════════════════════════════════════════════════════════════════════════════

def test_tiling_unit():
    """Host-side packed-size contract checks: no NPU, no ModelBuilder."""
    from triton_dist.mega_kernel_ascend.models_blade.tiling.catalog import (
        tiling_specs,
    )
    specs = tiling_specs()
    for key, size in _SPECS.items():
        assert specs[key].contract.packed_size == size, key
    print(f"[OK] cube_mix contracts ({len(_SPECS)} specs, sizes verified)")


def test_matmul():
    """bf16 matmul (matmulA5). Ref: fp32 matmul of the bf16 operands."""
    device_id = npu()
    M, N, K = 64, 256, 512
    a = torch.randn(M, K, dtype=torch.bfloat16, device="npu")
    b_row = torch.randn(K, N, dtype=torch.bfloat16, device="npu")
    c = torch.empty(M, N, dtype=torch.bfloat16, device="npu")
    ref = (a.float() @ b_row.float()).to(torch.bfloat16)

    b = ModelBuilder()
    b.make_ascendc_matmul(a, b_row, c)
    _run(b, "ascendc_matmulA5_compute", "ascendc_matmul")
    b.run(device_id=device_id)
    torch.testing.assert_close(ref, c, atol=1e-2, rtol=1e-2)
    print("[PASS] ascendc_matmul (bf16)")


def test_matmul_lmhead():
    """lm_head matmul (matmul_lmheadA5): B stored [N,K] column-major, the
    kernel computes A @ B^T."""
    device_id = npu()
    M, N, K = 64, 256, 512
    a = torch.randn(M, K, dtype=torch.bfloat16, device="npu")
    b_row = torch.randn(K, N, dtype=torch.bfloat16, device="npu")
    b_col = b_row.t().contiguous()
    c = torch.empty(M, N, dtype=torch.bfloat16, device="npu")
    ref = (a.float() @ b_row.float()).to(torch.bfloat16)

    b = ModelBuilder()
    b.make_ascendc_matmul_lmhead(a, b_col, c)
    _run(b, "ascendc_matmul_lmheadA5_compute", "ascendc_matmul_lmhead")
    b.run(device_id=device_id)
    torch.testing.assert_close(ref, c, atol=1e-2, rtol=1e-2)
    print("[PASS] ascendc_matmul_lmhead (bf16, col-major B)")


def test_matmul_f32_bf16():
    """bf16 x bf16 -> f32 matmul (matmulA5_f32_bf16): B [N,K] column-major;
    the kernel computes A @ B^T and keeps f32 precision."""
    device_id = npu()
    M, N, K = 64, 256, 512
    a = torch.randn(M, K, dtype=torch.bfloat16, device="npu")
    b_row = torch.randn(K, N, dtype=torch.bfloat16, device="npu")
    b_col = b_row.t().contiguous()
    c32 = torch.empty(M, N, dtype=torch.float32, device="npu")

    b = ModelBuilder()
    b.make_ascendc_matmul_f32_bf16(a, b_col, c32)
    _run(b, "ascendc_matmulA5_f32_bf16_compute", "ascendc_matmul_f32_bf16")
    b.run(device_id=device_id)
    torch.testing.assert_close(a.float() @ b_col.float().t(), c32,
                               atol=1e-2, rtol=1e-2)
    print("[PASS] ascendc_matmul_f32_bf16")


def test_matmul_transpose():
    """Strided-batched matmul (matmul_transpose): a [M,B,K], b [B,K,N],
    y [M,B,N] -- reference einsum mbk,bkn->mbn."""
    device_id = npu()
    M, N, K, B = 64, 256, 512, 4
    ta = torch.randn(M, B, K, dtype=torch.bfloat16, device="npu")
    tb = torch.randn(B, K, N, dtype=torch.bfloat16, device="npu")
    ty = torch.empty(M, B, N, dtype=torch.bfloat16, device="npu")

    b = ModelBuilder()
    b.make_ascendc_matmul_transpose(ta, tb, ty)
    _run(b, "ascendc_matmul_transpose_compute", "ascendc_matmul_transpose")
    b.run(device_id=device_id)
    ref_bmm = torch.einsum("mbk,bkn->mbn", ta.float(), tb.float())
    torch.testing.assert_close(ref_bmm.to(torch.bfloat16), ty,
                               atol=1e-2, rtol=1e-2)
    print("[PASS] ascendc_matmul_transpose (batched)")


def test_matmul_mxfp8():
    """MX-FP8 matmul (matmul_mxfp8), NZ-packed B. Vendor harness
    matmul_mxfp8.cpp + cpu_simulator.h: a [m,k] e4m3 uniform(-1,1); b
    NZ-packed [n/32, k/16, 16, 32] from row-major [n,k]; scales e8m0 with
    INDEPENDENT random codes 127+{0..3} (decorrelated "fake MX" data;
    scale_a [m,k/32], scale_b [n,k/32]); c [m,n] f32. Ref: fp32 dequant
    matmul with per-block 2^(code-127) scales. Vendor gate atol=rtol=1e-2."""
    device_id = npu()
    m, n, k = 1, 2048, 6144
    a = ((torch.rand(m, k, device="npu") * 2) - 1).to(torch.float8_e4m3fn)
    b_row = ((torch.rand(n, k, device="npu") * 2) - 1).to(torch.float8_e4m3fn)
    # NZ pack: b[n,k] -> res[n//32, k//16, k%16, n%32]
    b_nz = (b_row.view(n // 32, 32, k // 16, 16)
            .permute(0, 2, 3, 1).contiguous().view(n // 32, k // 16, 16, 32))
    scale_a = (127 + torch.randint(0, 4, (m, k // 32), device="npu")).to(torch.uint8)
    scale_b = (127 + torch.randint(0, 4, (n, k // 32), device="npu")).to(torch.uint8)
    c = torch.empty(m, n, dtype=torch.float32, device="npu")

    bld = ModelBuilder()
    bld.make_ascendc_matmul_mxfp8(a, b_nz, e8m0_view(scale_a),
                                  e8m0_view(scale_b), c)
    _run(bld, "ascendc_matmul_mxfp8_compute", "ascendc_matmul_mxfp8")
    bld.run(device_id=device_id)

    sa = e8m0_scale(scale_a).repeat_interleave(32, dim=-1)   # [m,k]
    sb = e8m0_scale(scale_b).repeat_interleave(32, dim=-1)   # [n,k]
    ref = (a.to(torch.float32) * sa) @ (b_row.to(torch.float32) * sb).t()
    torch.testing.assert_close(ref, c, atol=1e-2, rtol=1e-2)
    print("[PASS] ascendc_matmul_mxfp8 (NZ-packed B, f32 out)")


def test_matmul_fp8_transb():
    """MX-FP8 transB matmul (matmulA5_fp8_transB), plain 2D B. Vendor
    harness matmulA5_fp8_2d.cpp: M=4, K=2048, N=4096, seed 42; a/b ~
    N(0,0.3^2), genuine amax-based MX quant per 32-block along K (exp =
    floor(log2(amax))-8 clamped); a [M,K] e4m3, b [N,K] e4m3 (transB),
    scale_a [M,K/32] / scale_b [N,K/32] e8m0, c [M,N] bf16. Ref: dequant
    both sides, fp32 A @ B^T, bf16 round. Vendor gate rtol=1/128 (K>=2048)
    with max(1,|expect|) floor."""
    device_id = npu()
    torch.manual_seed(42)
    # CUBE_MIX_FP8_M: the harness case is M=4, but the kernel's
    # L1ConfigLargeN4096 tiles M in 16-row blocks -- m=4 exercises the
    # sub-tile path (suspected OOB read on A / OOB write on the epilogue,
    # hidden by the vendor harness's pool slack, exposed by torch's packed
    # allocations). M=16 isolates that variable.
    M, K, N = 4, 2048, 4096
    a = torch.randn(M, K, device="npu") * 0.3
    b = torch.randn(N, K, device="npu") * 0.3
    a_q, codes_a = mx_quant(a)
    b_q, codes_b = mx_quant(b)
    # Poison sentinel: distinguishes "kernel never wrote" (sentinel survives)
    # from "kernel wrote NaN" (sentinel overwritten) on failure.
    c = torch.full((M, N), 123.0, dtype=torch.bfloat16, device="npu")

    bld = ModelBuilder()
    bld.make_ascendc_matmul_mxfp8_colmajor(a_q, b_q, e8m0_view(codes_a),
                                           e8m0_view(codes_b), c)
    _run(bld, "ascendc_matmulA5_fp8_transB_compute", "ascendc_matmul_fp8_transb")
    bld.run(device_id=device_id)

    ref = (mx_dequant(a_q, codes_a) @ mx_dequant(b_q, codes_b).t()).to(torch.bfloat16)
    torch.testing.assert_close(ref, c, atol=1 / 128, rtol=1 / 128)
    print("[PASS] ascendc_matmul_fp8_transb (2D B, MX quant, bf16 out)")


def test_grouped_matmul_down():
    """W4A8 grouped matmul, down-projection (tiled_grouped_matmul_down_w4a8,
    Mix kernel). Vendor harness grouped_matmul_w4a8.cpp + gen_data.py: x
    [M,K] e4m3 MX-quantized per 32-k-block (emax=8); w Weight4BitnZ (see
    quant_w4_nz); group_list [G] i64 CUMSUM; scale_a [M,K/32/2,2] e8m0;
    scale_b [G,N,K/32/2,2] e8m0; active_experts [1+cnt] i32 ragged table
    ([0]=count); expert_depend [G] i64; y [M,N] bf16; expert [G] i64. Ref:
    dequant both sides, per-group fp32 matmul, bf16 round. Vendor gate
    rtol=1/32 (K<2048) with max(1,|expect|) floor."""
    device_id = npu()
    torch.manual_seed(42)
    G, rows, K, N = 8, 8, 256, 512
    M = G * rows

    x = torch.randn(M, K, device="npu")
    w = torch.randn(G, N, K, device="npu")
    x_q, codes_a = mx_quant(x)
    w_tensor, codes_b, w_deq = quant_w4_nz(w)

    group_list = torch.arange(1, G + 1, device="npu", dtype=torch.int64) * rows
    active_experts = torch.zeros(G + 1, dtype=torch.int32, device="npu")
    active_experts[0] = G
    active_experts[1:] = torch.arange(G, dtype=torch.int32, device="npu")
    expert_depend = torch.arange(G, dtype=torch.int64, device="npu")
    y = torch.empty(M, N, dtype=torch.bfloat16, device="npu")
    expert = torch.empty(G, dtype=torch.int64, device="npu")

    bld = ModelBuilder()
    bld.make_ascendc_grouped_matmul_down(
        x_q, w_tensor, group_list, e8m0_view(codes_a.reshape(M, -1, 2)),
        e8m0_view(codes_b.reshape(G, N, -1, 2)), active_experts,
        expert_depend, y, expert)
    _run(bld, "ascendc_grouped_matmul_w4a8_compute",
         "ascendc_grouped_matmul_down")
    bld.run(device_id=device_id)

    x_deq = mx_dequant(x_q, codes_a)
    ref = torch.empty(M, N, dtype=torch.float32, device="npu")
    for g in range(G):
        sl = slice(g * rows, (g + 1) * rows)
        ref[sl] = x_deq[sl] @ w_deq[g].t()
    torch.testing.assert_close(ref.to(torch.bfloat16), y,
                               atol=1 / 32, rtol=1 / 32)
    print("[PASS] ascendc_grouped_matmul_down (W4A8, bf16 out)")


def test_grouped_matmul_gateup_swiglu():
    """Fused W4A8 grouped gate/up matmul + SwiGLU + MX quant
    (tiled_grouped_matmul_gateup_swiglu_w4a8, Mix kernel). Inputs like the
    down variant, w = fused [gate;up] weight [G, N_g, K]; outputs:
    gate_up [M,N_g] bf16 (stage-1 matmul), y [M,N_g/2] e4m3, y_scale
    [M,ceil((N_g/2)/32)/2,2] e8m0, y_origin [M,N_g/2] bf16 (unquantized
    SwiGLU), expert [G] i64. Ref: stage-1 MX grouped matmul -> bf16;
    SwiGLU on the bf16 values (act/(1+exp(-act))*up in fp32) -> y_origin
    bf16; output MX quant per row per 32-col block: exp =
    floor(log2(amax))-8, y = e4m3(clamp(v*2^-exp,448)) (swiglu_group_quant
    OCP path, mirrors test_ascendc_swiglu_group_quant)."""
    device_id = npu()
    torch.manual_seed(42)
    G, rows, K, N_g = 4, 8, 256, 256          # N_g = 2 * intermediate
    M = G * rows
    D = N_g // 2                               # swiglu output width

    x = torch.randn(M, K, device="npu")
    w = torch.randn(G, N_g, K, device="npu")
    x_q, codes_a = mx_quant(x)
    w_tensor, codes_b, w_deq = quant_w4_nz(w)

    group_list = torch.arange(1, G + 1, device="npu", dtype=torch.int64) * rows
    active_experts = torch.zeros(G + 1, dtype=torch.int32, device="npu")
    active_experts[0] = G
    active_experts[1:] = torch.arange(G, dtype=torch.int32, device="npu")
    expert_depend = torch.arange(G, dtype=torch.int64, device="npu")
    gate_up = torch.empty(M, N_g, dtype=torch.bfloat16, device="npu")
    y = torch.empty(M, D, dtype=torch.float8_e4m3fn, device="npu")
    n_scale_cols = (D + 31) // 32
    y_scale = torch.empty(M, n_scale_cols // 2, 2, dtype=torch.uint8,
                          device="npu").view(torch.float8_e8m0fnu)
    y_origin = torch.empty(M, D, dtype=torch.bfloat16, device="npu")
    expert = torch.empty(G, dtype=torch.int64, device="npu")

    bld = ModelBuilder()
    bld.make_ascendc_grouped_matmul_gateup_swiglu_quant(
        x_q, w_tensor, group_list, e8m0_view(codes_a.reshape(M, -1, 2)),
        e8m0_view(codes_b.reshape(G, N_g, -1, 2)), active_experts,
        expert_depend, gate_up, y, y_scale, y_origin, expert)
    _run(bld, "ascendc_grouped_matmul_w4a8_swiglu_compute",
         "ascendc_grouped_matmul_gateup_swiglu")
    bld.run(device_id=device_id)

    # stage 1: grouped matmul -> bf16
    x_deq = mx_dequant(x_q, codes_a)
    ref_gu = torch.empty(M, N_g, dtype=torch.float32, device="npu")
    for g in range(G):
        sl = slice(g * rows, (g + 1) * rows)
        ref_gu[sl] = x_deq[sl] @ w_deq[g].t()
    ref_gu_bf = ref_gu.to(torch.bfloat16)
    torch.testing.assert_close(ref_gu_bf, gate_up,
                               atol=1 / 32, rtol=1 / 32)

    # stage 2: swiglu on the bf16 values -> y_origin
    gu = gate_up.to(torch.float32)
    act, up = gu[:, :D], gu[:, D:]
    ref_yo = (act / (1 + torch.exp(-act)) * up).to(torch.bfloat16)
    torch.testing.assert_close(ref_yo, y_origin, atol=1 / 32, rtol=1 / 32)

    # stage 3: MX output quant (swiglu_group_quant OCP semantics)
    yo = ref_yo.to(torch.float32).view(M, n_scale_cols, 32)
    amax = yo.abs().amax(dim=-1)
    exp = torch.where(
        amax > 0,
        torch.floor(torch.log2(amax.clamp_min(1e-30))) - 8,
        torch.zeros_like(amax))
    codes = (exp + 127).to(torch.uint8)                    # [M, cols]
    ref_scale = e8m0_scale(codes).unsqueeze(-1)            # [M, cols, 1]
    got_codes = y_scale.view(torch.uint8).reshape(M, n_scale_cols)
    # scale codes may flip by one power-of-two near block boundaries
    code_diff = (got_codes.to(torch.int16) - codes.to(torch.int16)).abs()
    assert (code_diff <= 1).all(), f"y_scale code flip: max {code_diff.max()}"
    y_deq = y.to(torch.float32).view(M, n_scale_cols, 32) * e8m0_scale(
        got_codes).unsqueeze(-1)

    bad_y = (y_deq - yo).abs() > (1 / 16 + (1 / 16) * yo.abs())
    rate_y = bad_y.float().mean().item()
    assert rate_y <= 0.005, f"y_deq mismatch rate {rate_y:.4%} > 0.5%"
    print(f"[PASS] y_deq mismatch rate {rate_y:.4%} <= 0.5%")
    print("[PASS] ascendc_grouped_matmul_gateup_swiglu "
          "(gate_up/y_origin/y/y_scale)")


def test_matmul_rope():
    """Fused matmul + RoPE (matmul_rope, Mix kernel). Vendor harness
    matmul_rope.cpp: batch=1, seq=1, heads=32, qc=192, qr=64, qn=512 (32
    heads on purpose: tNumHead>1 catches output row-stride bugs). x [bs,
    H*(qc+qr)] F32 uniform(-1,1); w [H, qc, qn] BF16 uniform(-1,1)
    consumed NON-transposed per head as [K=qc, N=qn]; sin/cos [bs, qr]
    BF16. y [bs, H, qn+qr] bf16: first qn per head = bf16(x_qc) @ w[h]
    (fp32 accumulate); last qr = RoPE of x's qr part -- interleaved input
    pairs, INTERLEAVED output: the kernel computes [lo|hi] internally then
    SplitHalfToInterleavedBf16
    re-interleaves before the store (rope_scatter_impl.h; the
    cpu_simulator.h golden's [lo|hi] output is stale -- same story as
    rms_norm_rope_scatter). workspace [bs, H*qc] bf16 (uninitialized
    scratch). Vendor gate atol=rtol=1e-2."""
    device_id = npu()
    bs, H, qc, qr, qn = 1, 32, 192, 64, 512
    x = (torch.rand(bs, H * (qc + qr), device="npu") * 2 - 1).float()
    w = ((torch.rand(H, qc, qn, device="npu") * 2 - 1)).to(torch.bfloat16)
    sin = ((torch.rand(bs, qr, device="npu") * 2 - 1)).to(torch.bfloat16)
    cos = ((torch.rand(bs, qr, device="npu") * 2 - 1)).to(torch.bfloat16)
    x[0, qc:qc + 2] = torch.tensor([257.0, 256.0], device="npu")
    sin[0, 0] = sin[0, qr // 2] = 1.0
    cos[0, 0] = cos[0, qr // 2] = 1.0
    y = torch.empty(bs, H, qn + qr, dtype=torch.bfloat16, device="npu")
    workspace = torch.empty(bs, H * qc, dtype=torch.bfloat16, device="npu")

    bld = ModelBuilder()
    bld.make_ascendc_matmul_rope(x, w, sin, cos, y, workspace)
    _run(bld, "ascendc_matmul_rope_compute", "ascendc_matmul_rope")
    bld.run(device_id=device_id)

    w_f = w.float()
    s_f, c_f = sin.float(), cos.float()
    seg = x.view(H, qc + qr)
    ref = torch.empty(bs, H, qn + qr, dtype=torch.float32, device="npu")
    # matmul half: x's qc part crosses a bf16 boundary (the kernel's
    # workspace holds the bf16 cast of X)
    x_qc = seg[:, :qc].to(torch.bfloat16).float()
    ref[0, :, :qn] = torch.einsum("hk,hkn->hn", x_qc, w_f)
    # rope half: interleaved pairs in, [lo|hi] computed, interleaved out
    half = qr // 2
    x_qr = seg[:, qc:].to(torch.bfloat16).float()
    even, odd = x_qr[:, 0::2], x_qr[:, 1::2]
    lo = even * c_f[0, :half] - odd * s_f[0, :half]
    hi = odd * c_f[0, half:] + even * s_f[0, half:]
    rope_out = torch.empty(H, qr, dtype=torch.float32, device="npu")
    rope_out[:, 0::2] = lo
    rope_out[:, 1::2] = hi
    ref[0, :, qn:] = rope_out
    torch.testing.assert_close(ref.to(torch.bfloat16), y, atol=1e-2, rtol=1e-2)
    assert y[0, 0, qn].item() == 0.0
    assert y[0, 0, qn + 1].item() == 512.0
    print("[PASS] ascendc_matmul_rope (matmul + rope interleaved)")


def test_kv_quant_sparse_flash_attention():
    """MLA-absorb sparse flash attention decode (kv_quant_sparse_flash_
    attention, Mix kernel) -- vendor harness case 7 (fp16_int8_pa_bsnd):
    PA_BSND key layout, fp8e4m3 latent + fp16 rope + fp32 group scales
    packed in 656-byte records. B=16, S1=3, heads=128, kvCapacity=256,
    sparseCount=128, sparseMode=3, blockSize=32; block_table [B,8] = flat
    permutation (i*5+3)%128; seq_k = [256, 205, ...]; value aliases key;
    workspace = 1-byte u8 stub. Attrs pinned by the tiling (see the call).
    Reference (BuildCpuGolden): scores over selected tokens = latent dot +
    rope dot, x softmax scale; dequantized K rounded to fp16 at each use;
    softmax probs rounded to fp16; out = prob-weighted sum rounded to
    fp16. Vendor gate (fp16): |diff| <= 2.5e-5 + 0.005*|want|, pass rate
    >= 99.5%."""
    device_id = npu()
    torch.manual_seed(7)
    B, S1, H, CAP, SP, BS = 16, 3, 128, 256, 128, 32
    MB, PB = CAP // BS, B * (CAP // BS)          # 8 blocks/batch, 128 physical
    QD, LAT, ROPE, GRP = 576, 512, 64, 128

    # query: vendor SignedValue grid (x/32 steps) in fp16
    q = ((torch.randint(0, 17, (B, S1, H, QD), device="npu") - 8)
         * 0.03125).to(torch.float16)
    # logical key records [B, CAP, 656]
    latent = torch.where(torch.randint(0, 2, (B, CAP, LAT), device="npu") == 0,
                         torch.tensor(0x38, dtype=torch.uint8, device="npu"),
                         torch.tensor(0xB8, dtype=torch.uint8, device="npu"))
    rope = ((torch.randint(0, 17, (B, CAP, ROPE), device="npu") - 8)
            * 0.015625).to(torch.float16)
    t_idx = torch.arange(CAP, device="npu").view(1, CAP, 1)
    g_idx = torch.arange(LAT // GRP, device="npu").view(1, 1, -1)
    b_idx = torch.arange(B, device="npu").view(-1, 1, 1)
    scales = 0.03125 + 0.00390625 * ((t_idx + g_idx + b_idx) % 4)
    rec = torch.cat([latent,
                     rope.view(torch.uint8).view(B, CAP, ROPE * 2),
                     scales.view(torch.uint8).view(B, CAP, 4 * 4)], dim=-1)
    # scatter to physical blocks: (b, t) -> block_table[b, t//BS], slot t%BS
    table = torch.tensor([(i * 5 + 3) % PB for i in range(B * MB)],
                         dtype=torch.int64, device="npu").view(B, MB)
    p_idx = table.view(B, MB, 1).expand(B, MB, BS).reshape(-1)
    t_idx2 = torch.arange(BS, device="npu").view(1, 1, BS).expand(B, MB, BS)
    key = torch.zeros(PB, BS, 1, 656, dtype=torch.uint8, device="npu")
    key.view(PB, BS, 656)[p_idx, t_idx2.reshape(-1)] = rec.reshape(-1, 656)

    seq_q = torch.full((B,), S1, dtype=torch.int32, device="npu")
    seq_k = torch.full((B,), CAP - 51, dtype=torch.int32, device="npu")
    seq_k[0] = CAP
    valid_kv = seq_k.to(torch.int64)
    i_idx = torch.arange(SP, device="npu").view(1, 1, -1)
    q_idx = torch.arange(S1, device="npu").view(1, -1, 1)
    b_idx2 = torch.arange(B, device="npu").view(-1, 1, 1)
    sparse = ((i_idx * 31 + q_idx * 13 + b_idx2 * 17) % valid_kv.view(-1, 1, 1))
    sparse_indices = sparse.to(torch.int32).view(B, S1, 1, SP).contiguous()
    block_table = table.to(torch.int32)
    out = torch.empty(B, S1, H, LAT, dtype=torch.float16, device="npu")
    workspace = torch.empty(1, dtype=torch.uint8, device="npu")

    bld = ModelBuilder()
    bld.make_ascendc_kv_quant_sparse_flash_attention(
        q, key, key, sparse_indices, block_table, seq_q, seq_k, out,
        workspace,
        layout_query="BSND", layout_kv="PA_BSND",
        scale_value=1.0 / math.sqrt(QD), sparse_mode=3,
        query_dtype=1, key_dtype=3, output_dtype=1,
        is_ascend_950=1, attention_mode=2, key_quant_mode=2,
        value_quant_mode=2, quant_scale_repo_mode=1, tile_size=128,
        rope_head_dim=64, sparse_block_size=1)
    _run(bld, "ascendc_kv_quant_sparse_flash_attention_compute",
         "ascendc_kvfa")
    bld.run(device_id=device_id)

    # reference: work from the logical records (scatter correctness is what
    # the kernel side must prove)
    lat = rec[..., :LAT].view(torch.float8_e4m3fn).to(torch.float32)
    ksc = rec[..., LAT + ROPE * 2:].view(torch.float32).view(B, CAP, 4)
    k_lat = (lat * ksc.repeat_interleave(GRP, dim=-1)).to(
        torch.float16).to(torch.float32)               # RoundToQueryType
    k_rope = rec[..., LAT:LAT + ROPE * 2].view(
        torch.float16).to(torch.float32)
    sel = sparse                                        # [B, S1, SP] token ids
    k_sel = k_lat[torch.arange(B, device="npu").view(-1, 1, 1), sel]
    r_sel = k_rope[torch.arange(B, device="npu").view(-1, 1, 1), sel]
    qf = q.to(torch.float32)
    scores = (torch.einsum("bqhd,bqtd->bqht", qf[..., :LAT], k_sel)
              + torch.einsum("bqhd,bqtd->bqht", qf[..., LAT:], r_sel)
              ) * (1.0 / math.sqrt(QD))
    probs = torch.softmax(scores, dim=-1).to(torch.float16).to(torch.float32)
    ref = torch.einsum("bqht,bqtd->bqhd", probs, k_sel).to(torch.float16)

    got = out.to(torch.float32)
    want = ref.to(torch.float32)
    assert torch.isfinite(got).all(), "non-finite output"
    bad = (got - want).abs() > (2.5e-5 + 0.005 * want.abs())
    rate = bad.float().mean().item()
    assert rate <= 0.005, f"kvfa mismatch rate {rate:.4%} > 0.5%"
    print(f"[PASS] ascendc_kvfa (PA_BSND, mismatch rate {rate:.4%} <= 0.5%)")


_QLI_B, _QLI_S1, _QLI_N1, _QLI_D, _QLI_S2, _QLI_SP, _QLI_BS = 2, 4, 64, \
    128, 2304, 2048, 128
_QLI_MB = (_QLI_S2 + _QLI_BS - 1) // _QLI_BS       # 18 logical blocks/batch


def test_quant_lightning_indexer():
    """DSA lightning indexer TopK (quant_lightning_indexer, Mix kernel) --
    vendor harness case "fp8_bf16_fp32": qk=FP8-E2M1-signed-unit bytes,
    weights bf16, scales f32, PA_BSND key layout. B=2, S1=4, N1=64, N2=1,
    D=128, s2=2304, actualSeqK=[2304,1536] (tensors; the ATTR copies are
    optional -- FillActualSeq falls back to defaults, the kernel reads the
    tensors), sparseCount=2048, sparseMode=3, blockSize=128 (18 blocks/
    batch, 36 physical, reverse block table 35-(b*18+l)). query
    [B,S1,N1,D] u8 (+-1 bytes 0x38/0xB8); key [36,128,1,128] u8 (PA
    scatter); weights [B,S1,N1] bf16 uniform[-130,130]; q_dequant_scale
    [B,S1,N1] f32 uniform[0,255]; k_dequant_scale [36,128,1] f32 (PA
    scatter of per-token scales uniform[0,65504]); out sparse_indices
    [B,S1,1,2048] i32 with -1 padding (poisoned -2 before the run).
    Reference (BuildCpuGolden): score[s2] = bf16( sum_g w*qs * relu(sum_d
    q*k) * ks ) with exact +-1 integer dots; stable-sorted desc TopK.
    Vendor gate (CheckTopK): order-insensitive; -1 padding counts; no
    duplicates; set differences allowed only for indices whose golden
    score is within 1e-4 RELATIVE of the row threshold."""
    device_id = npu()
    torch.manual_seed(11)
    B, S1, N1, D, S2, SP, BS, MB = (_QLI_B, _QLI_S1, _QLI_N1, _QLI_D,
                                    _QLI_S2, _QLI_SP, _QLI_BS, _QLI_MB)
    PB = B * MB                            # 36 physical blocks

    def pm1(shape):
        return torch.where(torch.randint(0, 2, shape, device="npu") == 0,
                           torch.tensor(0x38, dtype=torch.uint8, device="npu"),
                           torch.tensor(0xB8, dtype=torch.uint8, device="npu"))

    q_bytes = pm1((B, S1, N1, D))          # [B,S1,N1,D]
    qv = torch.where(q_bytes == 0x38, 1.0, -1.0)          # +-1
    kv_bytes = pm1((B, S2, D))             # logical key tokens
    kv = torch.where(kv_bytes == 0x38, 1.0, -1.0)

    weights = (torch.rand(B, S1, N1, device="npu") * 260 - 130
               ).to(torch.bfloat16)
    q_scale = torch.rand(B, S1, N1, device="npu") * 255
    k_scale = torch.rand(B, S2, device="npu") * 65504

    # PA scatter: block_table[b, l] = PB - 1 - (b*MB + l)
    l_idx = torch.arange(MB, device="npu")
    b_idx = torch.arange(B, device="npu")
    table = (PB - 1 - (b_idx.view(-1, 1) * MB + l_idx.view(1, -1)))
    block_table = table.to(torch.int32)
    key = torch.zeros(PB, BS, 1, D, dtype=torch.uint8, device="npu")
    key_scale = torch.zeros(PB, BS, 1, dtype=torch.float32, device="npu")
    for b in range(B):
        for l in range(MB):
            copy = min(BS, S2 - l * BS)
            key[table[b, l], :copy, 0] = kv_bytes[b, l * BS:l * BS + copy]
            key_scale[table[b, l], :copy, 0] = k_scale[b, l * BS:l * BS + copy]

    seq_q = torch.full((B,), S1, dtype=torch.int32, device="npu")
    seq_k = torch.tensor([S2, 1536], dtype=torch.int32, device="npu")
    sparse_indices = torch.full((B, S1, 1, SP), -2, dtype=torch.int32,
                                device="npu")
    # vendor schema workspace: block_table.dim(1) * key.dim(1) * 24*4*4
    workspace = torch.empty(MB * BS * 24 * 4 * 4, dtype=torch.uint8,
                            device="npu")

    bld = ModelBuilder()
    bld.make_ascendc_quant_lightning_indexer(
        q_bytes, key, weights, q_scale, key_scale, seq_q, seq_k, block_table,
        sparse_indices, workspace,
        layout_query="BSND", layout_key="PA_BSND", sparse_count=SP,
        sparse_mode=3, query_quant_mode=0, key_quant_mode=0,
        is_ascend_950=1, qk_dtype=6, weights_dtype=4, scale_dtype=5)
    _run(bld, "ascendc_quant_lightning_indexer_compute", "ascendc_qli")
    bld.run(device_id=device_id)

    # reference
    # dot[b,s1,g,s2] = sum_d qv[b,s1,g,d] * kv[b,s2,d]  (exact +-1 ints)
    dot = torch.einsum("bqgd,bsd->bqgs", qv, kv)
    relu = dot.clamp_min(0)
    ws = (weights.to(torch.float32) * q_scale)            # [B,S1,N1]
    red = torch.einsum("bqgs,bqg->bqs", relu, ws)         # [B,S1,S2]
    score = (red * k_scale.view(B, 1, S2)).to(torch.bfloat16).to(torch.float32)

    if os.environ.get("CUBE_MIX_DIAG"):
        # scoreGm 体检：全程 int32，uint16 仅作 view（torch 对 uint16
        # 几乎无算子支持——比较/where/ge/lt 全部未实现）
        wsb = workspace.cpu().view(torch.uint16).to(torch.int32)
        per = 2 * S2 * 2
        n_regions = wsb.numel() // (per // 2)
        nz_regions = []
        for r in range(n_regions):
            nz = int((wsb[r * per // 2:(r + 1) * per // 2] != 0).sum())
            if nz:
                nz_regions.append((r, nz))
        print(f"[DIAG] nonzero core-regions (of {n_regions}): "
              f"{nz_regions[:12]}")
        # 参照位型 → int32（全序编码前）
        ref_i32 = {(b, s): score[b, s].to(torch.bfloat16)
                   .view(torch.uint16).cpu().to(torch.int32)
                   for b in range(B) for s in range(S1)}
        for r, nz in nz_regions[:3]:
            sc = wsb[r * per // 2:(r + 1) * per // 2].view(2, S2)
            print(f"[DIAG] region {r} nz={nz}: row0[:8] {sc[0, :8].tolist()}"
                  f" row1[:8] {sc[1, :8].tolist()}")
            for (b, s), rb in ref_i32.items():
                # 全序编码：正分 bits+0x8000，负分 ~bits
                enc = torch.where(rb < 0x8000, rb + 0x8000,
                                  ~rb & 0xFFFF)
                m0 = int((sc[0, :64] == enc[:64]).sum())
                m1 = int((sc[1, :64] == enc[:64]).sum())
                if m0 > 48 or m1 > 48:
                    print(f"[DIAG] MATCH region{r} row({b},{s}): "
                          f"ws0={m0}/64 ws1={m1}/64")

    got = sparse_indices.view(B, S1, SP)
    # reference rows for the row-mapping diagnostic
    ref_rows = {}
    for b in range(B):
        for s in range(S1):
            valid = min(int(seq_k[b]) - int(seq_q[b]) + s + 1, int(seq_k[b]))
            valid = max(valid, 0)
            sel = min(valid, SP)
            srt_val, srt_idx = torch.sort(score[b, s], descending=True,
                                          stable=True)
            ref_rows[(b, s)] = (srt_idx[:sel], srt_val, sel, valid)
    if os.environ.get("CUBE_MIX_DIAG"):
        for key, (exp, _, sel, valid) in ref_rows.items():
            row = got[key]
            valids = row[row != -1]
            own = len(set(valids.tolist()) & set(exp.tolist()))
            cross = {k2: len(set(valids.tolist())
                             & set(v2[0].tolist()))
                     for k2, v2 in ref_rows.items() if k2 != key}
            print(f"[DIAG] row {key}: kernel-valid={valids.numel()} "
                  f"ref-sel={sel} overlap-with-own={own}/{sel} "
                  f"cross={cross}")
            diff = set(valids.tolist()) ^ set(exp.tolist())
            blocks = {}
            for i in diff:
                blocks[i // BS] = blocks.get(i // BS, 0) + 1
            print(f"[DIAG]   sym-diff={len(diff)}, "
                  f"per-{BS}-tok-block histogram: "
                  f"{dict(sorted(blocks.items()))}")
        # ── 谁读谁：输出行的 topk 与每个(区域,行)的 topk 对配 ──
        # 输出 = 读到的那个区域的 topk → 最高对配即读侧映射
        words32 = workspace.cpu().view(torch.uint16).to(torch.int32)
        cands = []
        for r in range(n_regions):
            reg = words32[r * per // 2:(r + 1) * per // 2].view(2, S2)
            if int((reg != 0).sum()) == 0:
                continue
            for j in (0, 1):
                # 全序解码：s>=0x8000 → 正分 bits=s-0x8000；
                # s<0x8000 → 负分 bits=~s
                bits = torch.where(reg[j] >= 0x8000, reg[j] - 0x8000,
                                   ~reg[j] & 0xFFFF)
                sc_f = bits.to(torch.uint16).view(
                    torch.bfloat16).to(torch.float32)
                cands.append((r, j, sc_f))
        print(f"[DIAG] read-mapping (candidates: "
              f"{[(r, j) for r, j, _ in cands]}):")
        for key, (exp, _, sel, valid) in ref_rows.items():
            row = got[key]
            gset = set(row[row != -1].tolist())
            c = len(gset)
            if c == 0 or not cands:
                continue
            scores = []
            for r, j, sc_f in cands:
                top = torch.topk(sc_f, min(c, S2)).indices.tolist()
                scores.append((len(gset & set(top)), r, j))
            scores.sort(reverse=True)
            print(f"[DIAG] row{key}: count={c} top3={scores[:3]}")
    for (b, s), (expect, srt_val, sel, valid) in ref_rows.items():
        threshold = srt_val[sel - 1].item() if sel > 0 else float("-inf")
        row = got[b, s]
        valids = row[row != -1]
        assert (valids >= 0).all() and (valids < valid).all(), \
            f"({b},{s}) index out of range"
        assert valids.numel() == sel, \
            f"({b},{s}) valid count {valids.numel()} != {sel}"
        assert (row == -1).sum() == SP - sel, \
            f"({b},{s}) -1 padding count"
        assert valids.unique().numel() == valids.numel(), \
            f"({b},{s}) duplicate indices"
        exp_set = set(expect.tolist())
        got_set = set(valids.tolist())
        for idx in (exp_set - got_set) | (got_set - exp_set):
            sc = score[b, s, idx].item()
            assert abs(sc - threshold) <= 1e-4 * max(abs(threshold),
                                                     1e-30), \
                f"({b},{s}) index {idx} differs off-threshold " \
                f"(score {sc}, threshold {threshold})"
    print("[PASS] ascendc_qli (topk set equivalence at threshold)")


def main():
    """Script entry: run this file through pytest (-v)."""
    import pytest
    raise SystemExit(pytest.main([__file__, "-v", "--forked"]))


if __name__ == "__main__":
    main()
