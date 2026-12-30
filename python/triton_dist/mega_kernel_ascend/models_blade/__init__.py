# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade-based megakernel package.
#
# Exports resolve lazily on attribute access so importing target pure-Host
# subpackages (target/ir/planning/scheduling/operators/serving) does not
# eagerly load legacy ModelBuilder, device kernels, or Triton backend state.
import importlib

_LAZY_EXPORTS = {
    "MEGA_BACKEND": ".compiler",
    "MegaKernelBackend": ".compiler",
    "ensure_mega_backend_registered": ".compiler",
    "mega_target": ".compiler",
    "MegaKernelDriver": ".driver",
    "ModelBuilder": ".model_builder",
    "TensorRef": ".memory",
    "ShmemHeap": ".shmem",
    "GraphCache": ".graph_cache",
    "HardwareProfile": ".tiling",
    "RuntimeTiling": ".tiling",
    "TilingDecision": ".tiling",
    "TilingOptions": ".tiling",
    "TilingRequest": ".tiling",
    "TilingSelection": ".tiling",
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        mod = importlib.import_module(_LAZY_EXPORTS[name], __name__)
        if name == "ModelBuilder":
            mod_compiler = importlib.import_module(".compiler", __name__)
            mod_compiler.ensure_mega_backend_registered()
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "MEGA_BACKEND", "MegaKernelBackend", "MegaKernelDriver",
    "ensure_mega_backend_registered",
    "ModelBuilder", "TensorRef", "ShmemHeap",
    "GraphCache",
    "HardwareProfile", "TilingOptions", "TilingDecision",
    "TilingRequest", "TilingSelection", "RuntimeTiling",
]
