# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Named matmul compute for blade megakernel (one Graph node -> one op_id branch).
# Constexpr params are filled in by the matching ``codegen_<op>`` in
# ``models_blade/tasks/linear.py``; keep the two in sync.

import triton
import triton.language as tl


@triton.jit
def matmul_compute(ios, args, tileid, tilecnt, BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr,
                   BLOCK_SIZE_K: tl.constexpr):
    """Blade matmul tile compute. Call site is emitted by ``codegen_linear``.

    Shared by Matmul / linear / fc1 / fc2 / qkv_proj / o_proj, the same way
    ``fc1_task_compute`` is shared on the mega_triton_kernel side. Body is a
    placeholder until blade tiling buffers are wired; NUM_STAGES / ALIGNMENT_K
    join the signature when the K loop that needs them exists.
    """
    # Keep the JIT happy with a trivial use of tile indices.
    _ = tileid + tilecnt


@triton.jit
def matmul_lmhead_compute(ios, args, tileid, tilecnt, BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr,
                          BLOCK_SIZE_K: tl.constexpr):
    """Blade lm_head matmul tile compute (small-M path). Body placeholder."""
    _ = tileid + tilecnt
