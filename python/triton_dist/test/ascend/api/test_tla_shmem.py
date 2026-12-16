import pytest
import torch
import triton_dist.language as dl
from triton_dist.language.extra import libshmem_device

tla = pytest.importorskip("triton.language.extra.tla")


@tla.jit
def _cube_scatter(output, pe, scoped: tla.constexpr):
    with tla.scope.cube():
        peer = dl.symm_at(output + 16, pe)
        tla.store_scalar(tla.view(peer, (1,)), 42)
        libshmem_device.quiet()
        if scoped:
            libshmem_device.barrier_all()
    if not scoped:
        libshmem_device.barrier_all()


@pytest.mark.parametrize("scoped", [False, True])
def test_tla_shmem_lowering(scoped):
    kernel = _cube_scatter.warmup(torch.int32, 1, scoped, grid=(1,))
    adapter = kernel.asm["ttadapter"]
    assert 'hacc.mode = "tla"' in adapter
    assert "hivm.func_core_type = #hivm.func_core_type<MIX>" in adapter
    assert (
        "distributed.extern_call" not in adapter
        and "distributed.symm_at" not in adapter
    )
    calls = [line for line in adapter.splitlines() if "hivm.hir.custom" in line]
    assert len(calls) == 3
    pointer = next(line for line in calls if '"dist.aclshmem_ptr_int32"' in line)
    assert "#hivm.tcore_type<CUBE>" in pointer and "-> memref<?xi32>" in pointer
    assert any(
        '"dist.aclshmem_quiet"' in line and "#hivm.tcore_type<CUBE>" in line
        for line in calls
    )
    barrier = next(line for line in calls if '"dist.aclshmem_barrier_all"' in line)
    assert "#hivm.tcore_type<CUBE_AND_VECTOR>" in barrier
    assert kernel.asm["npubin"]
