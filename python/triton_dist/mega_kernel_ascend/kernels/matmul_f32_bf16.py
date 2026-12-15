# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""BF16 NK matmul with FP32 output and compiler-owned Cube synchronization."""
import triton.language as tl
import triton.language.extra.tla as tla

# Both branches use automatic dependency fences and UnitFlag inference. Never
# mix the manually synchronized colmajor kernel into this compilation contract.
F32_COMPILER_OPTIONS = {"unit_flag": True, "disable_hivm_auto_inject_sync": False}

@tla.jit
def matmul_f32_bf16_compute(
    ios, args, tileid, tilecnt,
    BLOCK_SIZE_M: tla.constexpr, BLOCK_SIZE_N: tla.constexpr,
    BLOCK_SIZE_K: tla.constexpr, K: tla.constexpr,
):
    BM: tla.constexpr = BLOCK_SIZE_M
    BN: tla.constexpr = BLOCK_SIZE_N
    BK: tla.constexpr = BLOCK_SIZE_K
    tl.static_assert(BM % 16 == 0 and BN % 16 == 0 and BK % 16 == 0 and K > 0)
    with tla.scope.cube():
        ap = args.to(tl.pointer_type(tl.int32))
        m = tla.load_scalar(tla.view(ap, (1,)))
        n = tla.load_scalar(tla.view(ap + 1, (1,)))
        tm = tla.load_scalar(tla.view(ap + 3, (1,)))
        tn = tla.load_scalar(tla.view(ap + 4, (1,)))
        cols = tla.load_scalar(tla.view(ap + 5, (1,)))
        ip = ios.to(tl.pointer_type(tl.int64))
        x = tla.load_scalar(tla.view(ip, (1,))).to(tl.pointer_type(tl.bfloat16))
        w = tla.load_scalar(tla.view(ip + 1, (1,))).to(tl.pointer_type(tl.bfloat16))
        y = tla.load_scalar(tla.view(ip + 2, (1,))).to(tl.pointer_type(tl.float32))
        if BM == 16 and BN == 16 and K % BK == 0 and K > BK and K * 64 <= 512 * 1024:
            row0 = (tileid // cols).to(tl.int64) * tm
            col0 = (tileid % cols).to(tl.int64) * tn
            row_end = tl.minimum(row0 + tm, m)
            col_end = tl.minimum(col0 + tn, n)
            a = tla.alloc((K // 16, BM // 16, 16, 16), tl.bfloat16, space="l1")
            b = tla.alloc((K // 16, BN // 16, 16, 16), tl.bfloat16, space="l1")
            acc = tla.alloc((BN // 16, BM // 16, 16, 16), tl.float32, space="l0c")
            if m <= BM and tn == BN and n % BN == 0:
                rows = row_end - row0
                tla.load_gm_to_l1(tla.view(w + col0 * K, (BN, K), strides=(K, 1)), b)
                tla.load_gm_to_l1(tla.view(x + row0 * K, (rows, K), strides=(K, 1)), a)
                tla.cube.mmad(a, b, acc, transpose_b=True, clear_accum=True)
                tla.store_l0c_to_gm(
                    acc, tla.view(y + row0 * n + col0, (rows, BN), strides=(n, 1)),
                    tla.FixpipeL0C2GMParams(dma_mode=tla.FixpipeDMAMode.NZ2ND))
            else:
                for row in range(row0, row_end, BM):
                    rows = tl.minimum(BM, row_end - row)
                    tla.load_gm_to_l1(tla.view(x + row * K, (rows, K), strides=(K, 1)), a)
                    for col in range(col0, col_end, BN):
                        width = tl.minimum(BN, col_end - col)
                        tla.load_gm_to_l1(tla.view(w + col * K, (width, K), strides=(K, 1)), b)
                        tla.cube.mmad(a, b, acc, transpose_b=True, clear_accum=True)
                        tla.store_l0c_to_gm(
                            acc, tla.view(y + row * n + col, (rows, width), strides=(n, 1)),
                            tla.FixpipeL0C2GMParams(dma_mode=tla.FixpipeDMAMode.NZ2ND))
        else:
            a = tla.alloc((BK // 16, BM // 16, 16, 16), tl.bfloat16, space="l1")
            b = tla.alloc((BK // 16, BN // 16, 16, 16), tl.bfloat16, space="l1")
            acc = tla.alloc((BN // 16, BM // 16, 16, 16), tl.float32, space="l0c")
            row0 = (tileid // cols).to(tl.int64) * tm
            col0 = (tileid % cols).to(tl.int64) * tn
            row_end = tl.minimum(row0 + tm, m)
            col_end = tl.minimum(col0 + tn, n)
            for row in range(row0, row_end, BM):
                rows = tl.minimum(BM, row_end - row)
                for col in range(col0, col_end, BN):
                    width = tl.minimum(BN, col_end - col)
                    for phase in tl.static_range(2):
                        for ki in range(0 if phase == 0 else BK, BK if phase == 0 else K, BK):
                            live_k = tl.minimum(K - ki, BK)
                            tla.load_gm_to_l1(tla.view(x + row * K + ki, (rows, live_k), strides=(K, 1)), a)
                            tla.load_gm_to_l1(tla.view(w + col * K + ki, (width, live_k), strides=(K, 1)), b)
                            if K % BK and ki + BK > K:
                                tla.cube.mmad(a, b, acc, transpose_b=True, clear_accum=phase == 0,
                                              real_k=((K % BK + 15) // 16) * 16)
                            else:
                                tla.cube.mmad(a, b, acc, transpose_b=True, clear_accum=phase == 0)
                    tla.store_l0c_to_gm(
                        acc, tla.view(y + row * n + col, (rows, width), strides=(n, 1)),
                        tla.FixpipeL0C2GMParams(dma_mode=tla.FixpipeDMAMode.NZ2ND))
