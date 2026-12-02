# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Ascend NPU decentralized MLP test (fc1 -> silu_mul_up -> fc2) in mega_triton_kernel.
# Run: python -m triton_dist.mega_triton_kernel.test.ops.test_mlp_layer_ascend --device-id <ID>
import argparse
import logging
import os
import sys


# torch_impl_utils.py does `import flashinfer` at top-level; absent on NPU.
class _Mock:
    def __getattr__(self, _):
        return _Mock()

    def __call__(self, *a, **k):
        return _Mock()


sys.modules.setdefault("flashinfer", _Mock())

import torch
import triton
from triton_dist.mega_triton_kernel import ModelBuilder
from triton_dist.mega_triton_kernel.test.torch_impl_utils import torch_gate_silu_mul_up

logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device-id", type=int, default=0, help="Ascend NPU device index")
    parser.add_argument("--profile", default=False, action="store_true", help="enable profiling")
    parser.add_argument("--intra_kernel_profile", default=False, action="store_true",
                        help="enable intra kernel profiling")
    parser.add_argument("--enable_runtime_scheduler", default=False, action="store_true",
                        help="enable runtime scheduler")
    return parser.parse_args()


if __name__ == "__main__":
    log_level = (
        logging.DEBUG
        if os.getenv("TRITON_DIST_DEBUG", "").lower() in ("1", "true", "t")
        else logging.INFO
    )
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    args = parse_args()
    torch.npu.set_device(args.device_id)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.manual_seed(0)

    builder = ModelBuilder(
        device="npu",
        enable_profiling=args.intra_kernel_profile,
        enable_runtime_scheduler=args.enable_runtime_scheduler,
    )
    batch = 1
    seq_len = 16
    hidden_size = 5120
    tp_size = 1
    intermediate_size = 25600 // tp_size
    dtype = torch.bfloat16

    fc1_weight = torch.randn((intermediate_size * 2, hidden_size), dtype=dtype, device="npu")
    fc2_weight = torch.randn((hidden_size, intermediate_size), dtype=dtype, device="npu")
    mlp_layer_input = torch.randn((batch * seq_len, hidden_size), dtype=dtype, device="npu")
    fc1_out = torch.zeros((batch * seq_len, intermediate_size * 2), dtype=dtype, device="npu")
    act_out = torch.zeros((batch * seq_len, intermediate_size), dtype=dtype, device="npu")
    fc2_out = torch.zeros((batch * seq_len, hidden_size), dtype=dtype, device="npu")

    builder.make_fc1(mlp_layer_input, fc1_weight, fc1_out)
    builder.make_silu_mul_up(fc1_out, act_out)
    builder.make_fc2(act_out, fc2_weight, fc2_out)
    builder.compile()

    if logger.isEnabledFor(logging.DEBUG):
        logger.debug("logical blocks = %d", builder.num_logical_blocks)
        logger.debug("aic_wq = %s %s", builder.aic_wq_tensor.shape, builder.aic_wq_tensor.dtype)
        logger.debug("aiv_wq = %s %s", builder.aiv_wq_tensor.shape, builder.aiv_wq_tensor.dtype)
        logger.debug("aic counts = %s", builder.num_aic_tasks_tensor.cpu())
        logger.debug("aiv counts = %s", builder.num_aiv_tasks_tensor.cpu())
        logger.debug("scoreboard = %s stride=%s", builder.scoreboard.shape, builder.scoreboard.stride())
        logger.debug("task deps = %s %s", builder.task_deps_tensor.shape, builder.task_deps_tensor.cpu())
        logger.debug("DSL source:\n%s", builder._dsl_src)

    def alloc_fn(size, alignment, stream):
        return torch.empty(size, device="npu", dtype=torch.int8)

    triton.set_allocator(alloc_fn)
    num_iter = 30
    for _ in range(num_iter):
        tmp_input = torch.randn(mlp_layer_input.shape, dtype=dtype, device="npu")
        mlp_layer_input.copy_(tmp_input)
        builder.run()

        fc1_out_ref = torch.nn.functional.linear(mlp_layer_input, fc1_weight)
        act_out_ref = torch_gate_silu_mul_up(fc1_out_ref)
        fc2_out_ref = torch.nn.functional.linear(act_out_ref, fc2_weight)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("fc1_out_ref = %s", fc1_out_ref[0, -8:])
            logger.debug("fc1_out     = %s", fc1_out[0, -8:])
        torch.testing.assert_close(fc1_out_ref, fc1_out, atol=0, rtol=0)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("act_out_ref = %s", act_out_ref[0, -8:])
            logger.debug("act_out     = %s", act_out[0, -8:])
        torch.testing.assert_close(act_out_ref, act_out, atol=0, rtol=0)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("fc2_out_ref = %s", fc2_out_ref[0, -8:])
            logger.debug("fc2_out     = %s", fc2_out[0, -8:])
        torch.testing.assert_close(fc2_out_ref, fc2_out, atol=0, rtol=0)

    print("[OK] test_mlp_layer_ascend passed: mega-kernel fc1->silu_mul_up->fc2 matches "
          f"torch on NPU ({builder.device_prop.NUM_SMS} SMs, {num_iter} iter).")
    builder.finalize()
