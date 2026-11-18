// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#pragma once

#include <cstdlib>
#include <stdexcept>

// Runtime configuration: changing this value does not specialize the worker.
inline int td_aicpu_profile_level() {
    const char *value = std::getenv("PROFILE_FILTER_LEVEL");
    if (!value || !*value) return 0;
    if (value[0] < '0' || value[0] > '5' || value[1] != '\0') {
        throw std::runtime_error("PROFILE_FILTER_LEVEL must be an integer from 0 to 5");
    }
    return value[0] - '0';
}
