# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import os

import pytest
import shmem as ash
import torch
import torch.distributed as dist

import triton
import triton.language as tl
from triton_dist.language.extra import libshmem_device
from triton_dist.language.extra.ascend import libaclshmem_device

from shmem_api_test_utils import capture_extern, check_extern_lowering

SYNC_OPS = [
    ("sync", "aclshmem_sync", True, "CUBE_AND_VECTOR"),
    ("sync_all", "aclshmem_sync_all", False, "CUBE_AND_VECTOR"),
    ("sync_vec", "aclshmemx_sync_vec", True, "VECTOR"),
    ("sync_vec_all", "aclshmemx_sync_vec_all", False, "VECTOR"),
]

pytestmark = [pytest.mark.dist]

G_ASH_SIZE = 1024 * 1024 * 1024


def _get_ash_ip_port():
    ash_port = os.environ.get("ASH_MASTER_PORT", "8666")
    ash_addr = os.environ.get("ASH_MASTER_ADDR", "127.0.0.1")
    return f"tcp://{ash_addr}:{ash_port}"


def _init_aclshmem(rank, world_size):
    ret = ash.set_conf_store_tls(False, "")
    if ret != 0:
        raise ValueError("[ERROR] set_conf_store_tls failed")
    attributes = ash.InitAttr()
    attributes.my_rank = rank
    attributes.n_ranks = world_size
    attributes.local_mem_size = G_ASH_SIZE
    attributes.ip_port = _get_ash_ip_port()
    attributes.option_attr.data_op_engine_type = ash.OpEngineType.MTE
    ret = ash.aclshmem_init(attributes)
    if ret != 0:
        raise ValueError("[ERROR] aclshmem_init failed")


@pytest.mark.ci
@pytest.mark.parametrize("name,symbol,has_team,core_type", SYNC_OPS)
@pytest.mark.parametrize("public", [False, True])
def test_sync_extern_abi(monkeypatch, name, symbol, has_team, core_type, public):
    semantic, calls = capture_extern(monkeypatch)
    monkeypatch.setattr(libshmem_device._shmem_module, "_module", libaclshmem_device)
    module = libshmem_device if public else libaclshmem_device
    team = tl.constexpr(0)
    args = [team] if has_team else []
    assert getattr(module, name)(*args, _semantic=semantic) == "extern_result"
    assert calls == [
        (
            [("cast", team, tl.int32)] if has_team else [],
            {(tl.int32,) if has_team else (): (symbol, ())},
        )
    ]


@pytest.mark.ci
@pytest.mark.parametrize("name,symbol,has_team,core_type", SYNC_OPS)
@pytest.mark.parametrize("mixed", [False, True])
def test_sync_extern_lowering(name, symbol, has_team, core_type, mixed):
    check_extern_lowering(
        symbol, ["i32"] if has_team else [], None, core_type, True, mixed
    )


@triton.jit
def sync_all_kernel():
    if tl.program_id(axis=0) == 0:
        libshmem_device.sync_all()


@triton.jit
def sync_kernel(team: tl.constexpr):
    if tl.program_id(axis=0) == 0:
        libshmem_device.sync(team)


@triton.jit
def sync_vec_all_kernel():
    if tl.program_id(axis=0) == 0:
        libshmem_device.sync_vec_all()


@triton.jit
def sync_vec_kernel(team: tl.constexpr):
    if tl.program_id(axis=0) == 0:
        libshmem_device.sync_vec(team)


@triton.jit
def counter_increment_kernel(counter_ptr, peer_rank: tl.constexpr):
    if tl.program_id(axis=0) == 0:
        val = libshmem_device.g(counter_ptr, peer_rank)
        libshmem_device.int_p(counter_ptr, val + 1, peer_rank)
        libshmem_device.quiet()


def run_test_sync_ops(rank, world_size):
    _init_aclshmem(rank, world_size)

    counter = ash.aclshmem_create_tensor([1], dtype=torch.int32, device_id=rank)
    counter.copy_(torch.zeros_like(counter))

    next_peer = (rank + 1) % world_size

    sync_all_kernel[1, 1, 1]()
    print(f"Rank {rank}: sync_all OK")

    team = tl.constexpr(0)
    sync_kernel[1, 1, 1](team)
    print(f"Rank {rank}: sync OK")

    sync_vec_all_kernel[1, 1, 1]()
    print(f"Rank {rank}: sync_vec_all OK")

    sync_vec_kernel[1, 1, 1](team)
    print(f"Rank {rank}: sync_vec OK")

    for i in range(5):
        counter_increment_kernel[1, 1, 1](counter, next_peer)
        sync_all_kernel[1, 1, 1]()

    dist.barrier()
    assert counter[0].cpu() == 5, f"Rank {rank}: counter mismatch"
    print(f"Rank {rank}: sync with RMA OK")

    dist.barrier()
    ash.aclshmem_free_tensor(counter)
    _ = ash.aclshmem_finalize()


@pytest.mark.dist
def test_sync_ops_kernel(dist_test):
    dist_test(run_test_sync_ops, world_size=2)
