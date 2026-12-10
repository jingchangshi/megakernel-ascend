# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# CONDITION: ASCEND
"""Exercise the native CutH plan through the TD automatic tiling entry point."""

from triton_dist.mega_kernel_ascend.test.ops.test_moe_finalize_routing_v2_blade import run_case


def main():
    run_case("auto", prune=True)


if __name__ == "__main__":
    main()
