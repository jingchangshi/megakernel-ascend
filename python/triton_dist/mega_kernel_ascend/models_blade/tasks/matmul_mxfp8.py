# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""TLA-only MXFP8 specialization and registration."""
from ...core.registry import OpIOPolicy, registry
from ...kernels.matmul_mxfp8 import mxfp8_pipeline


def _codegen(task, nz):
    from ..tiling.ops.matmul_mxfp8 import use_cached_a
    b = task.inner_block
    m, k = map(int, task.io_tensors[0][0].shape)
    n = int(task.io_tensors[1][0].shape[1])
    constants = dict(BM=b['BLOCK_SIZE_M'], BN=b['BLOCK_SIZE_N'],
                     BK=b['L1_BLOCK_SIZE_K'],
                     M=m, N=n, K=k, NZ=nz, MANUAL=True,
                     PREFETCH=nz or ((b['BLOCK_SIZE_N'] >= 192 or
                         (k == 2048 and b['L1_BLOCK_SIZE_K'] == 1536)) and k > b['L1_BLOCK_SIZE_K']),
                     MULTI_BUFFER=False, CACHE_A=use_cached_a(nz, m, n, k, b))
    return '\nmxfp8_pipeline(ios, args, tileid, tilecnt, ' + ', '.join(
        f'{key}={value!r}' for key, value in constants.items()) + ')\n'


def codegen_matmul_mxfp8(task):
    return _codegen(task, True)


def codegen_matmul_mxfp8_colmajor(task):
    return _codegen(task, False)


for name, codegen, key in (
    ('matmul_mxfp8', codegen_matmul_mxfp8, 'matmul_mxfp8.mn.nz'),
    ('matmul_mxfp8_colmajor', codegen_matmul_mxfp8_colmajor, 'matmul_mxfp8.mn.nk.colmajor'),
):
    registry.register_op(
        op_type=name, compute=mxfp8_pipeline, codegen_func=codegen,
        wire_op_name=name, device_core='aic', tiling_spec_key=key,
        compiler_options={'disable_hivm_auto_inject_sync': True},
        io_policy=OpIOPolicy(external=True, weight_input_indices=frozenset({1, 3})),
    )
