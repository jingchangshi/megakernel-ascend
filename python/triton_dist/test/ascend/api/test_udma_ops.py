# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
import os

import pytest
import shmem as ash
import torch
import torch.distributed as dist

import triton
import triton.language as tl
from triton_dist.language.extra import libshmem_device

G_ASH_SIZE = 1024 * 1024 * 1024
TEST_ELEMS = 32
UDMA_TEST_DTYPES = {
    "float16": torch.float16,
    "float32": torch.float32,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "uint8": torch.uint8,
    "uint16": torch.uint16,
    "uint32": torch.uint32,
    "uint64": torch.uint64,
    "bfloat16": torch.bfloat16,
}


def _get_ash_ip_port():
    ash_port = os.environ.get("ASH_MASTER_PORT", "8666")
    ash_addr = os.environ.get("ASH_MASTER_ADDR", "127.0.0.1")
    return f"tcp://{ash_addr}:{ash_port}"


@triton.jit
def udma_put_nbi_kernel(src, dst, num_elements: tl.constexpr, peer_rank: tl.constexpr):
    if tl.program_id(axis=0) == 0:
        libshmem_device.udma_put_nbi(dst, src, num_elements, peer_rank)
        libshmem_device.udma_quiet(peer_rank)


@triton.jit
def udma_put_signal_nbi_kernel(
    src,
    dst,
    signal_ptr,
    num_elements: tl.constexpr,
    signal_value,
    peer_rank: tl.constexpr,
):
    if tl.program_id(axis=0) == 0:
        libshmem_device.udma_put_signal_nbi(
            dst,
            src,
            num_elements,
            signal_ptr,
            signal_value,
            peer_rank,
        )
        libshmem_device.udma_quiet(peer_rank)


def _init_udma_aclshmem(rank, world_size):
    ret = ash.set_conf_store_tls(False, "")
    if ret != 0:
        raise ValueError("[ERROR] set_conf_store_tls failed")
    attributes = ash.InitAttr()
    attributes.my_rank = rank
    attributes.n_ranks = world_size
    attributes.local_mem_size = G_ASH_SIZE
    attributes.ip_port = _get_ash_ip_port()
    attributes.option_attr.data_op_engine_type = ash.OpEngineType(
        ash.OpEngineType.MTE.value | ash.OpEngineType.UDMA.value
    )
    ret = ash.aclshmem_init(attributes)
    if ret != 0:
        raise ValueError("[ERROR] aclshmem_init failed")


def _build_payload(rank, elems, dtype):
    values = torch.arange(1, elems + 1, dtype=torch.int64) + rank * 64
    if dtype.is_floating_point:
        values = values.to(torch.float32) / 4
    else:
        # Exercise high bits too, including values outside signed ranges.
        bits = torch.iinfo(dtype).bits
        if dtype == torch.uint64:
            values |= torch.iinfo(torch.int64).min
        elif bits > 8:
            values += 1 << (bits - 2 if dtype.is_signed else bits - 1)
        if dtype.is_signed:
            values[::2] *= -1
        elif bits == 8:
            values += 128
    return values.to(dtype=dtype)


def run_test_udma_distributed(rank, world_size, dtype_name):
    _init_udma_aclshmem(rank, world_size)

    send_peer = tl.constexpr((rank + 1) % world_size)
    dtype = UDMA_TEST_DTYPES[dtype_name]
    src = None
    dst = None
    signal_storage = None
    put_actual = None
    signal_actual = None
    signal_data_actual = None

    try:
        src = ash.aclshmem_create_tensor([TEST_ELEMS], dtype=dtype, device_id=rank)
        dst = ash.aclshmem_create_tensor([TEST_ELEMS], dtype=dtype, device_id=rank)
        signal_storage = ash.aclshmem_create_tensor(
            [1], dtype=torch.int64, device_id=rank
        )
        signal_ptr = signal_storage.view(torch.uint64)

        # Byte views avoid unsupported torch-npu arithmetic for unsigned dtypes.
        # Kernel arguments retain their original dtype for typed extern dispatch.
        src.view(torch.uint8).copy_(
            _build_payload(rank, TEST_ELEMS, dtype).view(torch.uint8)
        )
        dst.view(torch.uint8).zero_()
        signal_storage.zero_()
        torch.npu.synchronize()
        dist.barrier()

        udma_put_nbi_kernel[(1, 1, 1)](src, dst, TEST_ELEMS, send_peer)
        torch.npu.synchronize()
        dist.barrier()
        torch.npu.synchronize()
        put_actual = dst.view(torch.uint8).cpu()

        dst.view(torch.uint8).zero_()
        signal_storage.zero_()
        torch.npu.synchronize()
        dist.barrier()

        signal_value = (1 << 40) + rank + 1
        udma_put_signal_nbi_kernel[(1, 1, 1)](
            src,
            dst,
            signal_ptr,
            TEST_ELEMS,
            signal_value,
            send_peer,
        )
        torch.npu.synchronize()
        dist.barrier()
        torch.npu.synchronize()
        signal_data_actual = dst.view(torch.uint8).cpu()
        signal_actual = signal_storage.cpu().item()
    finally:
        torch.npu.synchronize()
        if src is not None:
            ash.aclshmem_free_tensor(src)
        if dst is not None:
            ash.aclshmem_free_tensor(dst)
        if signal_storage is not None:
            ash.aclshmem_free_tensor(signal_storage)
        _ = ash.aclshmem_finalize()

    recv_rank = (rank - 1 + world_size) % world_size
    expected = _build_payload(recv_rank, TEST_ELEMS, dtype).view(torch.uint8)
    expected_signal = (1 << 40) + recv_rank + 1
    assert torch.equal(put_actual, expected), f"Rank {rank}: UDMA put mismatch"
    assert torch.equal(
        signal_data_actual, expected
    ), f"Rank {rank}: UDMA put-with-signal data mismatch"
    assert (
        signal_actual == expected_signal
    ), f"Rank {rank}: UDMA signal expected {expected_signal}, got {signal_actual}"


# PIPE_S UDMA is not available on A3 CI devices, so this runtime test is not marked ci.
@pytest.mark.parametrize("dtype_name", UDMA_TEST_DTYPES)
@pytest.mark.dist
def test_udma_ops(dist_test, dtype_name):
    dist_test(run_test_udma_distributed, world_size=2, args=(dtype_name,))
