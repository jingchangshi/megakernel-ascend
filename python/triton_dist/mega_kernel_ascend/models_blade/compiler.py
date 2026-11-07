# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Megakernel backend for the Blade route.
#
# Reuses the whole triton-ascend stage pipeline (ttir -> ttadapter -> npubin) by
# subclassing ``AscendBackend``; the only injection is the megakernel bitcode in
# ``parse_options``, which has to happen before bishengir runs. The compiled
# object itself needs no interception -- the npubin stage output *is* the ``.o``
# bishengir produced, and triton already persists it in the kernel cache.
#
# Lives under a distinct target backend string so that ``make_backend``'s
# single-active-backend assertion still sees exactly one candidate for plain
# "npu" compiles. Registration happens in this package's __init__; selection is
# by passing ``target=`` explicitly to ``triton.compile``.
from __future__ import annotations

from pathlib import Path
import os
from typing import Any

from triton.backends.ascend.compiler import AscendBackend
from triton.backends.compiler import GPUTarget

# NOTE: importing AscendBackend at module scope means this module exposes two
# concrete BaseBackend subclasses, which triton's _find_concrete_subclasses
# rejects. That only runs on the entry-point discovery path; registration here
# is done at runtime from __init__, which bypasses it. Switching to an entry
# point would require hiding this import inside a function.

MEGA_BACKEND = "npu-mega"


def get_tritondist(arch: str) -> str:
    """Path to the megakernel device bitcode.

    Installed alongside ``libdevice.10.bc`` in the ascend backend's ``lib/``, so
    the directory is derived from ``get_libdevice()`` rather than recomputed --
    that path has to be correct already or ordinary compiles would fail.
    """
    from triton.backends.ascend.compiler import get_libdevice
    return str(Path(get_libdevice()).parent)


def mega_target() -> GPUTarget:
    """The current Ascend target, renamed to select :class:`MegaKernelBackend`.

    Derived from the live driver target rather than rebuilt, so arch and
    warp_size stay whatever the Ascend driver reports (it uses warp_size=0);
    only the backend string differs.
    """
    from triton.runtime.driver import driver
    npu = driver.active.get_current_target()
    return GPUTarget(MEGA_BACKEND, npu.arch, npu.warp_size)


class MegaKernelBackend(AscendBackend):
    """AscendBackend that links the megakernel bitcode and publishes the ``.o``.
    """

    @staticmethod
    def supports_target(target: GPUTarget):
        # Strictly MEGA_BACKEND: accepting "npu" too would make this a second
        # candidate in make_backend() and break every ordinary compile.
        return target.backend == MEGA_BACKEND

    def __init__(self, target: GPUTarget) -> None:
        self.mega_target = target
        super().__init__(target)
        object.__setattr__(self, "target", GPUTarget("npu", target.arch, target.warp_size))
        self.binary_ext = "npubin"
        self.binary_extensions = {"npubin", "mlirbc"}

    def hash(self):
        return str(self.mega_target)

    def parse_options(self, opts) -> Any:
        opts = dict(opts)
        export_dir = opts.pop("mk_export_dir", os.environ.get("TRITON_ASCEND_EXPORT_DIR"))
        options = super().parse_options(opts)
        lib_dir = get_tritondist(options.arch)

        megakernel_bitcodes = [
            "megakernel_op.mix.aic.c310.bc",
            "megakernel_op.mix.aiv.c310.bc",
            "megakernel_op.aiv.c310.bc",
            "megakernel_op.aic.c310.bc",
        ]
        object.__setattr__(options, "bisheng_options",
                           options.bisheng_options
                           + " ".join([f" -cce-link-aicore-ll-module {lib_dir}/{bc}" for bc in megakernel_bitcodes])
                           )
        if export_dir:
            # Link prebuilt exports alongside MK's bitcode.
            from triton_dist.tools.ascend_exports import append_link_options, load_all
            object.__setattr__(options, "bisheng_options",
                               append_link_options(options.bisheng_options, load_all(export_dir),
                                                   arch=options.arch))
        return options

    def add_stages(self, stages, options, language):
        super().add_stages(stages, options, language)
        if "ttadapter" not in stages:  # pure-SIMT path skips ttadapter
            return
        orig = stages["ttadapter"]

        def ttadapter_megakernel(src, metadata):
            result = orig(src, metadata)
            # This triton-ascend has no explicit AutoBlockify off switch:
            # TRITON_ALL_BLOCKS_PARALLEL is deprecated and ignored
            # (_is_auto_map_parallel_blocks_enabled is hardcoded True), and
            # auto_blockify_size only applies when that env var is set.
            metadata["has_auto_blockify_blacklist_op"] = True
            return result

        stages["ttadapter"] = ttadapter_megakernel

