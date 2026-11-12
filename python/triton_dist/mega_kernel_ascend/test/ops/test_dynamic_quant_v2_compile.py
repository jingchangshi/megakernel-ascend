# EXEC: timeout --signal=KILL 1260s %test_cmd
# CONDITION: ASCEND
# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Offline direct and Blade FP8 compilation; no NPU launch.

The framework invokes this file directly. By default, both backends run in
separate processes and private compiler caches. Requires the installed Ascend
Triton/CANN toolchain and Megakernel support bitcode for Blade compilation.
Hardware-query shims provide compile metadata only; the direct backend does
not import Blade.

Run from the repository root, retaining the configured vendor environment:
    PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}" python -u \
        python/triton_dist/mega_kernel_ascend/test/ops/test_dynamic_quant_v2_compile.py
Use --backend direct or --backend blade to check just one backend.
"""

import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
from unittest.mock import patch


def _run_backend(backend, arch):
    path = Path(__file__).resolve()
    command = [sys.executable, "-u", str(path), "--backend", backend]
    if arch:
        command.extend(("--arch", arch))
    environment = os.environ.copy()
    python_root = path.parents[4]
    inherited_path = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = str(python_root) + (
        os.pathsep + inherited_path if inherited_path else ""
    )
    with tempfile.TemporaryDirectory(prefix=f"dynamic-quant-v2-{backend}-") as cache:
        environment["TRITON_CACHE_DIR"] = cache
        with subprocess.Popen(
            command, cwd=python_root.parent, env=environment,
            stdin=subprocess.DEVNULL, start_new_session=True,
        ) as process:
            try:
                returncode = process.wait(timeout=600)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                # Stop compiler descendants before removing their private cache.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
                raise
            if returncode:
                raise subprocess.CalledProcessError(returncode, command)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("both", "direct", "blade"), default="both")
    parser.add_argument(
        "--arch", help="Target architecture (default: Ascend910_9599 direct; Ascend950PR_9579 Blade)",
    )
    args = parser.parse_args(argv)
    if args.backend == "both":
        failures = []
        for backend in ("direct", "blade"):
            print(f"[RUN] {backend} offline compilation", flush=True)
            try:
                _run_backend(backend, args.arch)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                print(f"[FAIL] {backend} offline compilation: {error}", file=sys.stderr, flush=True)
                failures.append(backend)
        if failures:
            raise SystemExit("Failed offline compilation: " + ", ".join(failures))
        print("[PASS] direct and Blade offline compilation; no device launch", flush=True)
        return

    arch = args.arch or ("Ascend910_9599" if args.backend == "direct" else "Ascend950PR_9579")
    # Compiler package discovery imports autotuning metadata that otherwise
    # queries a live device. Supply only architecture metadata, never launch.
    os.environ["TRITON_COMPILE_ONLY"] = "1"
    if args.backend == "direct":
        os.environ["TRITON_ASCEND_ARCH"] = arch
    else:
        os.environ["TRITON_DISABLE_FFTS"] = "1"
        os.environ["TRITON_MEGAKERNEL"] = "1"

    from triton.backends.ascend.driver import NPUDriver, NPUUtils

    actual_which = shutil.which
    with ExitStack() as stack:
        if args.backend == "blade" and actual_which("npu-smi") is None:
            stack.enter_context(patch.object(
                shutil, "which",
                side_effect=lambda name: "/usr/bin/true" if name == "npu-smi" else actual_which(name),
            ))
        stack.enter_context(patch.object(NPUUtils, "get_arch", return_value=arch))
        stack.enter_context(patch.object(NPUDriver, "get_current_device", return_value=0))
        stack.enter_context(patch.object(
            NPUUtils, "get_device_properties",
            return_value={"max_shared_mem": 1, "num_aicore": 24, "num_vectorcore": 48},
        ))
        # The binary compiler checks core limits separately from device
        # properties; its default implementation initializes a real NPU.
        stack.enter_context(patch.object(NPUUtils, "has_device_limit", return_value=False))
        if args.backend == "direct":
            compile_direct(arch)
        else:
            compile_blade(arch)


def compile_direct(arch):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    if __package__:
        from .test_dynamic_quant_v2_direct import load_direct_kernel
    else:
        from test_dynamic_quant_v2_direct import load_direct_kernel

    kernel = load_direct_kernel()
    for mode in (False, True):
        for n in (128, 513, 3072):
            source = ASTSource(
                fn=kernel,
                signature={"x_ptr": "*bf16", "y_ptr": "*fp8e4nv",
                           "scale_ptr": "*fp32", "offset_ptr": "*fp32",
                           "N": "constexpr", "BLOCK_N": "constexpr",
                           "IS_SYMMETRICAL": "constexpr"},
                constexprs={"N": n, "BLOCK_N": 256, "IS_SYMMETRICAL": mode},
            )
            compiled = triton.compile(source, target=GPUTarget("npu", arch, 0),
                                      options={"enable_fp_fusion": False})
            assert compiled.asm.get("npubin"), "Compiler did not produce an NPU binary"
            print(f"[PASS] direct {arch} N={n} symmetric={mode}", flush=True)


def compile_blade(arch):
    from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
    import torch
    from triton.backends.compiler import GPUTarget
    from triton_dist.mega_kernel_ascend.models_blade import model_builder
    from triton_dist.mega_kernel_ascend.models_blade.tiling import HardwareProfile

    with patch.object(model_builder, "mega_target", return_value=GPUTarget("npu-mega", arch, 0)):
        # Exercise manual and automatic row tiling through the standard backend.
        for automatic in (False, True):
            builder = model_builder.ModelBuilder(
                prune=automatic, hardware=HardwareProfile.pinned("950"),
            )
            try:
                x = torch.empty((19, 513), dtype=torch.bfloat16)
                # Include asymmetric and symmetric operations in each dispatch.
                for mode in (False, True):
                    builder.make_dynamic_quant_v2(
                        x, torch.empty_like(x, dtype=torch.float8_e4m3fn),
                        torch.empty(19, dtype=torch.float32),
                        torch.empty(19, dtype=torch.float32),
                        is_symmetrical=mode,
                        **({} if automatic else {"TILE_ROWS": 3}),
                    )
                export_ops = builder.export_ops

                def offline_manifest(*args, **kwargs):
                    manifest = export_ops(*args, **kwargs)
                    # Export subprocesses need the parent's no-device compiler shim too.
                    with manifest.open("a") as output:
                        output.write(
                            "\nfrom unittest.mock import patch\n"
                            "patch('triton.backends.ascend.driver.NPUUtils.has_device_limit', "
                            "return_value=False).start()\n"
                        )
                    return manifest

                with patch.object(builder, "export_ops", side_effect=offline_manifest):
                    compile_exported(builder)
                print(
                    f"[PASS] Blade {arch} "
                    f"tiling={'automatic' if automatic else 'manual'} "
                    "both modes compiled; no device launch",
                    flush=True,
                )
            finally:
                builder.finalize()


if __name__ == "__main__":
    main()
