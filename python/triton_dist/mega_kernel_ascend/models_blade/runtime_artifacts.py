# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Installed wire headers and identities of artifacts consumed by TD sessions."""
import hashlib
import os
from pathlib import Path
from typing import NamedTuple
from triton.runtime.driver import driver


def driver_include_paths(directory=None):
    """Use installed wire headers, or the canonical headers in a checkout."""
    directory = (Path(__file__).parent if directory is None else Path(directory)).resolve()
    local = directory / "include"
    required = ("OpGraph.h", "TileGraph.h", "WireEndian.h")
    if (local / "TritonDistributed").exists():
        if all((local / "TritonDistributed" / name).is_file() for name in required):
            return (local,)
        raise RuntimeError("megakernel wire headers are missing; reinstall the complete TD package")
    source = directory.parents[3] / "include" if len(directory.parents) > 3 else local
    if all((source / "TritonDistributed" / name).is_file() for name in required):
        return local, source
    raise RuntimeError("megakernel wire headers are missing; reinstall the complete TD package")


class CallbackArtifact(NamedTuple):
    path: str
    identity: str
    context: int

    def __fspath__(self):
        return self.path


def resolve_callback(path=None):
    """Preserve TD's callback lookup and metadata ABI; do not build or load code."""
    previous = path if isinstance(path, CallbackArtifact) else None
    candidate = Path(os.fspath(path) if path is not None else "libprint_callback.so")
    if (not candidate.is_absolute() and len(candidate.parts) == 1 and
            candidate.name in ("libdefault_callback.so", "libprint_callback.so", "libskip_inactive_callback.so")):
        candidate = Path(os.environ.get("MEGA_KERNEL_HOME", ".")) / candidate
    candidate = candidate.parent.resolve(strict=True) / candidate.name
    context = {"libdefault_callback.so": 0, "libskip_inactive_callback.so": 2}.get(candidate.name, 1)
    resolved = candidate.resolve(strict=True)
    identity = str(resolved) + ":" + hashlib.sha256(resolved.read_bytes()).hexdigest()
    result = CallbackArtifact(str(candidate), identity, context)
    if previous is not None and result != previous:
        raise RuntimeError("callback artifact changed; rebuild the prepared session")
    return result


def device_bitcode_identity(directory=None):
    """Invalidate compiled graphs when TD's linked device helpers change."""
    from triton.backends.ascend.device_object import file_digest

    if directory is None:
        try:
            import torch_npu  # noqa: F401 - ensure libtorch_npu.so is loaded before Triton Ascend driver probe
        except ImportError:
            pass
        arch = driver.active.get_current_target().arch
        from triton.backends.ascend.compiler import get_libdevice

        directory = Path(get_libdevice(arch)).parent
    directory = Path(directory)
    paths = [directory / f"megakernel_op.{variant}.c310.bc" for variant in ("aic", "aiv", "mix.aic", "mix.aiv")]
    paths.extend(sorted(directory.glob("dtile_ascendc_*.c310.o")))
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        digest.update(bytes.fromhex(file_digest(path)))
    return digest.hexdigest()


def launch_plan_identity(graph, tiles, tiling_data):
    """Identify a host launch plan independently of caller-owned addresses."""
    from copy import deepcopy
    from triton_dist.mega_triton_kernel.core.op_graph import serialize_opgraph
    from triton_dist.mega_triton_kernel.core.tile_graph import serialize_tilegraph
    graph = deepcopy(graph)
    for tensor in graph.tensors:
        tensor.desc.external_addr = 0
    digest = hashlib.sha256(serialize_opgraph(graph))
    digest.update(serialize_tilegraph(tiles))
    for payload in tiling_data:
        digest.update(len(payload).to_bytes(8, 'little'))
        digest.update(payload)
    return digest.hexdigest()
