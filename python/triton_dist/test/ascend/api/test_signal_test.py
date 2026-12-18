# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

from types import SimpleNamespace

import pytest
import shmem as ash
import torch
import torch.distributed as dist

import triton
import triton.language as tl
from triton_dist.language.extra import libshmem_device
from triton_dist.language.extra.ascend import libaclshmem_device

from shmem_api_test_utils import capture_extern, check_extern_lowering
from utils import init_aclshmem


SIGNAL_TEST_TYPES = [
    (tl.float32, "float", "f32"),
    (tl.int8, "int8", "i8"),
    (tl.int16, "int16", "i16"),
    (tl.int32, "int32", "i32"),
    (tl.int64, "int64", "i64"),
    (tl.uint8, "uint8", "i8"),
    (tl.uint16, "uint16", "i16"),
    (tl.uint32, "uint32", "i32"),
    (tl.uint64, "uint64", "i64"),
]

G_ASH_SIZE = 1024 * 1024 * 1024


def _init_aclshmem(rank, world_size):
    init_aclshmem(rank, world_size, G_ASH_SIZE, ash.OpEngineType.MTE)


@pytest.mark.ci
@pytest.mark.parametrize("dtype,suffix,ir_type", SIGNAL_TEST_TYPES)
@pytest.mark.parametrize("public", [False, True])
def test_signal_test_abi(monkeypatch, dtype, suffix, ir_type, public):
    del ir_type
    semantic, calls = capture_extern(monkeypatch)
    monkeypatch.setattr(libshmem_device._shmem_module, "_module", libaclshmem_device)
    module = libshmem_device if public else libaclshmem_device
    ptr = SimpleNamespace(dtype=tl.pointer_type(dtype))
    cmp_op = tl.constexpr(libshmem_device.ACLSHMEM_CMP_EQ)
    cmp_val = object()
    result = module.signal_test(ptr, cmp_op, cmp_val, _semantic=semantic)
    assert result == "extern_result"
    assert result.attrs == {"distributed.core_type": "cube_or_vector"}
    expected_type_map = {
        (tl.pointer_type(ty), tl.int32, ty): (
            f"aclshmem_{ty_suffix}_test",
            tl.int32,
        )
        for ty, ty_suffix, _ in SIGNAL_TEST_TYPES
    }
    assert calls == [
        (
            [ptr, ("cast", cmp_op, tl.int32), ("cast", cmp_val, dtype)],
            expected_type_map,
        )
    ]


@pytest.mark.ci
@pytest.mark.parametrize("dtype", [tl.float16, tl.bfloat16, tl.float64, tl.int1])
def test_signal_test_rejects_unsupported_dtype(monkeypatch, dtype):
    semantic, calls = capture_extern(monkeypatch)
    ptr = SimpleNamespace(dtype=tl.pointer_type(dtype))
    with pytest.raises(ValueError, match="unsupported signal dtype"):
        libaclshmem_device.signal_test(
            ptr,
            tl.constexpr(libshmem_device.ACLSHMEM_CMP_EQ),
            0,
            _semantic=semantic,
        )
    assert not calls


@pytest.mark.ci
@pytest.mark.parametrize("dtype,suffix,ir_type", SIGNAL_TEST_TYPES)
@pytest.mark.parametrize("mixed", [False, True])
def test_signal_test_lowering(dtype, suffix, ir_type, mixed):
    del dtype
    check_extern_lowering(
        f"aclshmem_{suffix}_test",
        [f"!tt.ptr<{ir_type}>", "i32", ir_type],
        "i32",
        "CUBE_OR_VECTOR",
        False,
        mixed,
    )


@triton.jit
def signal_test_ring_kernel(sig_ptr, my_rank: tl.constexpr, world_size: tl.constexpr):
    if tl.program_id(axis=0) == 0:
        next_pe = (my_rank + 1) % world_size
        expected = my_rank + 1
        libshmem_device.signal_op(
            sig_ptr,
            next_pe + 1,
            libshmem_device.ACLSHMEM_SIGNAL_SET,
            next_pe,
        )
        while libshmem_device.signal_test(
            sig_ptr,
            libshmem_device.ACLSHMEM_CMP_EQ,
            expected,
        ) == 0:
            pass


def _run_signal_test_ring(rank, world_size):
    _init_aclshmem(rank, world_size)
    sig_ptr = ash.aclshmem_create_tensor([1], dtype=torch.int32, device_id=rank)
    try:
        sig_ptr.zero_()
        dist.barrier()
        signal_test_ring_kernel[(1, 1, 1)](sig_ptr, rank, world_size)
        dist.barrier()
        expected = rank + 1
        actual = sig_ptr.cpu().item()
        assert actual == expected, (
            f"Rank {rank}: signal_test ring expected {expected}, got {actual}"
        )
    finally:
        dist.barrier()
        ash.aclshmem_free_tensor(sig_ptr)
        ash.aclshmem_finalize()


@pytest.mark.ci
@pytest.mark.dist
def test_signal_test_ring(dist_test):
    dist_test(_run_signal_test_ring, world_size=2)
