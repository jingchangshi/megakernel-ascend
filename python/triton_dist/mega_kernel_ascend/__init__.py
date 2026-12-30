# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Package entry. Submodules are loaded lazily on attribute access so importing
# pure-Host packages (e.g. target/ir/planning/scheduling) does not eagerly load
# device kernels or query the active NPU driver.
import importlib


def __getattr__(name: str):
    if name in ("ModelBuilder", "ScoreboardModelBuilder"):
        mod = importlib.import_module(".facade", __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    if name == "kernels":
        mod = importlib.import_module(".kernels", __name__)
        globals()["kernels"] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["ModelBuilder", "ScoreboardModelBuilder", "kernels"]
