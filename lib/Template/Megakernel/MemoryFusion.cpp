// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#include "kernel_operator.h"
#include "memory_fusion.h"

extern "C" __aicore__ __attribute__((always_inline)) void
_mlir_ciface_td_mk_fusion_wait_v1(uint64_t sync, int32_t inner) {
    tdMkFusionWait(reinterpret_cast<__gm__ uint64_t *>(sync), inner);
}
extern "C" __aicore__ __attribute__((always_inline)) void
_mlir_ciface_td_mk_fusion_notify_v1(uint64_t sync, int32_t inner) {
    tdMkFusionNotify(reinterpret_cast<__gm__ uint64_t *>(sync), inner);
}
