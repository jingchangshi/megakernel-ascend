# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Code generator for Blade megakernel. 对标 GPU mega_triton_kernel/core/code_generator.py.
#
# Only generates source string. exec is done by ModelBuilder.

_MEGA_KERNEL_TEMPLATE = '''
import triton
import triton_dist
import triton.language as tl
import triton_dist.language as dl
from triton_dist.mega_kernel_ascend.kernels.task_context_blade import (
    Context, Scoreboard,
    global_block_idx, query_ts_condition, wait_ts_ready,
    STAGE_START, STAGE_AICPU_HS, STAGE_READY, STAGE_START_LOOP,
    STAGE_QUIT, STAGE_QUIT_ACK,
    QUIT_OPCODE, TASK_RING_SIZE,
)

@triton_dist.jit
def kernel(ctxData):
    # === 1. Init ===
    block_idx = global_block_idx()
    ctx = Context(ctxData)
    lctx = ctx.scoreboard_ref(block_idx)
    lctx.reset()

    # === 2. Handshake ===
    lctx.set_status(STAGE_START)
    lctx.wait()
    lctx.set_status(STAGE_READY)
    lctx.set_status(STAGE_START_LOOP)

    # === 3. Wait DATA_MAIN_BASE ===
    wait_ts_ready()
    # SetSyncBaseAddr (TODO)

    # === 4. Main loop ===
    last_cond = 0
    running = True

    while running:
        dmb = query_ts_condition()
        dmb_low = (dmb & 0xFFFFFFFF).to(tl.int32)

        if last_cond != dmb_low:
            idx = last_cond % TASK_RING_SIZE
            ring = lctx.fetch_task(idx)
            op_id = ring.get_opId()

            if op_id == QUIT_OPCODE:
                running = False
            else:
                # Read dependInfo + scoreboradPtr from TaskEle
                tileid = ring.get_tileid()
                tilecnt = ring.get_tilecnt()
                opctx = ctx.opcontext_ref(op_id)

                # === wait_deps wrapper only for A3===
                # lctx.wait_deps(depend_info)

                ios = ctxData + opctx.args_offset()
                if ring.get_data() != 0:
                    args = ring.get_data()
                else:
                    args = ctxData + opctx.tiling_offset()
                # TODO: replace op_id with task_type
                {dispatch_call}

                # === notify wrapper for A3 ===
                # lctx.release_tile(scoreboard, tile_id)

                dl.ascend.set_cond(last_cond + 1)
                last_cond = last_cond + 1

    # === 5. Quit ===
    lctx.set_lastInfo(ctx.opcontext_ref(0).addr())
    lctx.quit()
'''


def make_mega_kernel_src(dispatch_fn):
    """Generate megakernel source string from dispatch function.

    对标 GPU make_mega_kernel_src(tasks_dispatch_code, ...).
    """
    dispatch_name = dispatch_fn.__name__
    return _MEGA_KERNEL_TEMPLATE.format(
        dispatch_call=f"{dispatch_name}(op_id, ios, args, tileid, tilecnt)"
    )


class CodeGenerator:
    """对标 GPU CodeGenerator class."""

    def generate_code(self, dispatch_fn):
        """Generate megakernel source string. 对标 GPU CodeGenerator.generate_code(tasks, options)."""
        return make_mega_kernel_src(dispatch_fn)
