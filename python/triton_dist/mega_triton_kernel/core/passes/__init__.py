# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Graph optimization passes. ``Graph`` declares which passes it runs as a
# static field and drives them via ``Graph.run_passes()``.
from .base import Pass
from .dep_prune import DepPrunePass

__all__ = ["Pass", "DepPrunePass"]
