# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Pass framework for graph-level optimization.
#
# The base class is deliberately free of any graph specialization: it only
# fixes the calling convention, i.e. ``run()`` takes no arguments and
# returns whether anything changed. Each concrete pass takes whatever it
# operates on in its own constructor and stores it as a field.
from __future__ import annotations


class Pass:
    """Base class for an optimization pass.

    Subclasses bind their target in their own ``__init__`` and implement
    :meth:`run`, which mutates that target in place and returns ``True``
    if anything changed. Each pass keeps its own internal state.
    """

    def __init__(self):
        pass

    def run(self) -> bool:
        raise NotImplementedError
