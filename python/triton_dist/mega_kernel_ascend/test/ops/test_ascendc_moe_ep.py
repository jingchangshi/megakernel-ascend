# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Blade megakernel EP (expert parallelism) op set, mirroring the vendor
# harnesses examples/operators/moe_{metadata_exchange,dispatch,combine}:
#
#   metadata_exchange: per-rank cumsum column -> [E, P] matrix
#   dispatch:  expand rows -> peer exchange -> local-expert recv window
#   combine:  local-expert output rows -> peer return -> token rows
#
# Route is deterministic and identical on every rank (owner =
# (source + row) % rankSize, expert = owner * L + source % L), so each
# rank reconstructs every peer's expected contribution locally. Every
# op is its own megakernel launch (vendor harness form); rounds are
# serialized with host barriers while the shared sync-slot epochs carry.
#
# Prerequisites: shmem package
#
# Run: python -m triton_dist.mega_kernel_ascend.test.ops.test_moe_ep
# CONDITION: ASCEND

import os

import torch
import torch.distributed as dist

import shmem as ash

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.test.ascend.api.conftest import run_dist_test

g_ash_size = 1024 * 1024 * 1024
WORLD_SIZE = int(os.environ.get("MOE_EP_WORLD_SIZE", "2"))
ROUNDS = int(os.environ.get("MOE_EP_ROUNDS", "3"))
# Vendor harness constants (moe_dispatch/moe_combine .cpp).
SEND_ROWS = 4
LOCAL_EXPERTS = 2
HIDDEN = 64
SCALE_GROUPS = HIDDEN // 64
SYNC_BYTES = 4 * 8 * 16 * 4  # kSyncWords * int32


def _get_ash_ip_port():
    ash_port = os.environ.get("ASH_MASTER_PORT", "8792")
    ash_addr = os.environ.get("ASH_MASTER_ADDR", "127.0.0.1")
    return f"tcp://{ash_addr}:{ash_port}"


def _init_aclshmem(rank, world_size):
    if ash.set_conf_store_tls(False, "") != 0:
        raise ValueError("[ERROR] set_conf_store_tls failed")
    attributes = ash.InitAttr()
    attributes.my_rank = rank
    attributes.n_ranks = world_size
    attributes.local_mem_size = g_ash_size
    attributes.ip_port = _get_ash_ip_port()
    attributes.option_attr.data_op_engine_type = ash.OpEngineType.MTE
    if ash.aclshmem_init(attributes) != 0:
        raise ValueError("[ERROR] aclshmem_init failed")


def _token_marker(round_, rank, packed_row):
    return (round_ * 37 + rank * 17 + packed_row) & 0xFF


def _build_route(world_size):
    """counts[expert * P + source] / cumsum, vendor BuildRouteCase."""
    global_experts = world_size * LOCAL_EXPERTS
    counts = [0] * (global_experts * world_size)
    for source in range(world_size):
        for row in range(SEND_ROWS):
            owner = (source + row) % world_size
            expert = owner * LOCAL_EXPERTS + source % LOCAL_EXPERTS
            counts[expert * world_size + source] += 1
    cumsum = list(counts)
    for source in range(world_size):
        running = 0
        for expert in range(global_experts):
            index = expert * world_size + source
            running += counts[index]
            cumsum[index] = running
    return counts, cumsum


def _expected_dispatch(rank, world_size, round_):
    """Owner-window layout, vendor BuildExpected."""
    counts, cumsum = _build_route(world_size)
    tokens, scales = [], []
    local_cumsum = [0] * LOCAL_EXPERTS
    local_active = [0] * (LOCAL_EXPERTS + 1)
    recv_rows = 0
    active_count = 0
    for local_expert in range(LOCAL_EXPERTS):
        expert = rank * LOCAL_EXPERTS + local_expert
        expert_rows = 0
        for source in range(world_size):
            rows = counts[expert * world_size + source]
            packed_begin = (0 if expert == 0 else
                             cumsum[(expert - 1) * world_size + source])
            for row in range(rows):
                marker = _token_marker(round_, source, packed_begin + row)
                tokens.append(marker)
                scales.append(marker ^ 0x5A)
            expert_rows += rows
        recv_rows += expert_rows
        local_cumsum[local_expert] = recv_rows
        if expert_rows > 0:
            active_count += 1
            local_active[active_count] = local_expert
    local_active[0] = active_count
    return tokens, scales, local_cumsum, local_active


def _owner_input(rank, world_size, round_):
    """Owner-window bf16 rows, vendor BuildOwnerInput (for combine)."""
    counts, cumsum = _build_route(world_size)
    rows = []
    for local_expert in range(LOCAL_EXPERTS):
        expert = rank * LOCAL_EXPERTS + local_expert
        for source in range(world_size):
            rows_n = counts[expert * world_size + source]
            packed_begin = (0 if expert == 0 else
                            cumsum[(expert - 1) * world_size + source])
            for row in range(rows_n):
                rows.append(_token_marker(round_, source, packed_begin + row))
    return rows


def _comm_shmem(rank, payload_bytes):
    buf = ash.aclshmem_create_tensor(
        [SYNC_BYTES + payload_bytes], dtype=torch.uint8, device_id=rank)
    buf.zero_()
    torch.npu.synchronize()  # sync slot must read 0 before the first launch
    return buf


def _metadata_worker(rank, world_size):
    _init_aclshmem(rank, world_size)
    counts, cumsum = _build_route(world_size)
    global_experts = world_size * LOCAL_EXPERTS
    shmem_buf = _comm_shmem(rank, 4096)

    for round_ in range(ROUNDS):
        builder = ModelBuilder()
        local_cumsum = torch.tensor(
            [cumsum[e * world_size + rank] for e in range(global_experts)],
            dtype=torch.int64, device=f"npu:{rank}")
        matrix = torch.empty(global_experts, world_size,
                             dtype=torch.int64, device=f"npu:{rank}")
        builder.make_ascendc_moe_metadata_exchange(
            local_cumsum, matrix, shmem_buf, rank=rank,
            rank_size=world_size, global_expert_num=global_experts)
        builder.compile()
        dist.barrier()
        builder.run(device_id=rank)
        torch.npu.synchronize()
        got = matrix.cpu()
        want = torch.tensor(
            [[cumsum[e * world_size + s] for s in range(world_size)]
             for e in range(global_experts)], dtype=torch.int64)
        assert torch.equal(got, want), f"rank{rank} matrix mismatch"
        dist.barrier()


def _dispatch_worker(rank, world_size):
    _init_aclshmem(rank, world_size)
    counts, cumsum = _build_route(world_size)
    global_experts = world_size * LOCAL_EXPERTS
    local_experts = LOCAL_EXPERTS
    capacity_rows = SEND_ROWS * world_size
    x_bytes = SEND_ROWS * HIDDEN
    aligned_x = (x_bytes + 63) // 64 * 64
    scale_bytes = SEND_ROWS * SCALE_GROUPS * 2
    shmem_buf = _comm_shmem(rank, aligned_x + scale_bytes)

    for round_ in range(ROUNDS):
        builder = ModelBuilder()
        exp_x = torch.empty(SEND_ROWS, HIDDEN,
                            dtype=torch.float8_e4m3fn, device=f"npu:{rank}")
        exp_sc = torch.empty(SEND_ROWS, SCALE_GROUPS, 2,
                             dtype=torch.float8_e8m0fnu, device=f"npu:{rank}")
        x_view = exp_x.view(torch.uint8)
        sc_view = exp_sc.view(torch.uint8)
        for row in range(SEND_ROWS):
            marker = _token_marker(round_, rank, row)
            x_view[row].fill_(marker)
            sc_view[row].fill_(marker ^ 0x5A)
        matrix = torch.tensor(
            [[cumsum[e * world_size + s] for s in range(world_size)]
             for e in range(global_experts)],
            dtype=torch.int64, device=f"npu:{rank}")
        recv_x = torch.zeros(capacity_rows, HIDDEN,
                              dtype=torch.float8_e4m3fn, device=f"npu:{rank}")
        # torch_npu has no zeros kernel for DT_FLOAT8_E8M0; zero a U8 view.
        recv_sc = torch.zeros(capacity_rows, SCALE_GROUPS, 2,
                              dtype=torch.uint8,
                              device=f"npu:{rank}").view(torch.float8_e8m0fnu)
        local_cumsum = torch.zeros(local_experts, dtype=torch.int64,
                                    device=f"npu:{rank}")
        local_active = torch.zeros(local_experts + 1, dtype=torch.int32,
                                    device=f"npu:{rank}")
        builder.make_ascendc_moe_dispatch(
            exp_x, exp_sc, matrix, recv_x, recv_sc, local_cumsum,
            local_active, shmem_buf, rank=rank, rank_size=world_size,
            global_expert_num=global_experts)
        builder.compile()
        dist.barrier()
        builder.run(device_id=rank)
        torch.npu.synchronize()
        tokens, scales, want_cumsum, want_active = _expected_dispatch(
            rank, world_size, round_)
        # recv_x/recv_sc are full-capacity windows; only the first
        # len(tokens) rows are written by the dispatch op. Compare the
        # written prefix and require the vendor-zero padding to remain.
        got_x = recv_x.view(torch.uint8).cpu()[:len(tokens)]
        want_x = torch.tensor(tokens, dtype=torch.uint8).unsqueeze(
            1).expand(len(tokens), HIDDEN)
        assert torch.equal(got_x, want_x), (
            f"rank{rank} r{round_} recv_x mismatch: "
            f"{(got_x != want_x).sum().item()} bytes")
        got_sc = recv_sc.view(torch.uint8).cpu()[:len(tokens)].flatten()
        want_sc = torch.tensor(scales, dtype=torch.uint8).repeat_interleave(2)
        assert torch.equal(got_sc, want_sc), (
            f"rank{rank} r{round_} recv_scale mismatch")
        assert torch.equal(
            local_cumsum.cpu(),
            torch.tensor(want_cumsum, dtype=torch.int64)), (
            f"rank{rank} r{round_} local_cumsum mismatch")
        assert torch.equal(
            local_active.cpu(),
            torch.tensor(want_active, dtype=torch.int32)), (
            f"rank{rank} r{round_} local_active mismatch")
        dist.barrier()


def _combine_worker(rank, world_size):
    _init_aclshmem(rank, world_size)
    counts, cumsum = _build_route(world_size)
    global_experts = world_size * LOCAL_EXPERTS
    capacity_rows = SEND_ROWS * world_size
    shmem_buf = _comm_shmem(rank, SEND_ROWS * HIDDEN * 2)

    for round_ in range(ROUNDS):
        builder = ModelBuilder()
        markers = _owner_input(rank, world_size, round_)
        # The recv window has fixed capacity; padding rows beyond the
        # vendor-written prefix are never returned (combine reads only
        # cumsum-addressed rows), so zero-fill the remainder like the
        # C++ harness's full BuildOwnerInput window.
        local_out = torch.zeros(
            capacity_rows, HIDDEN, dtype=torch.bfloat16,
            device=f"npu:{rank}")
        local_out[:len(markers)] = torch.tensor(
            markers, dtype=torch.bfloat16,
            device=f"npu:{rank}").unsqueeze(1)
        matrix = torch.tensor(
            [[cumsum[e * world_size + s] for s in range(world_size)]
             for e in range(global_experts)],
            dtype=torch.int64, device=f"npu:{rank}")
        returned = torch.zeros(SEND_ROWS, HIDDEN, dtype=torch.bfloat16,
                               device=f"npu:{rank}")
        builder.make_ascendc_moe_combine(
            local_out, matrix, returned, shmem_buf, rank=rank,
            rank_size=world_size, global_expert_num=global_experts)
        builder.compile()
        dist.barrier()
        builder.run(device_id=rank)
        torch.npu.synchronize()
        # bf16 marker values are exact integers <= 255; compare in the
        # value domain (bf16 bit patterns are NOT the integer encoding).
        got = returned.cpu().to(torch.int32)
        want = torch.tensor(
            [_token_marker(round_, rank, row) for row in range(SEND_ROWS)],
            dtype=torch.int32).unsqueeze(1).expand(SEND_ROWS, HIDDEN)
        assert torch.equal(got, want), (
            f"rank{rank} r{round_} combine mismatch: "
            f"{(got != want).sum().item()} elems")
        dist.barrier()


def test_moe_metadata_exchange():
    run_dist_test(_metadata_worker, world_size=WORLD_SIZE)


def test_moe_dispatch():
    run_dist_test(_dispatch_worker, world_size=WORLD_SIZE)


def test_moe_combine():
    run_dist_test(_combine_worker, world_size=WORLD_SIZE)


if __name__ == "__main__":
    import sys
    import traceback
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    failures = []
    for name in ("metadata", "dispatch", "combine"):
        if which not in ("all", name):
            continue
        try:
            run_dist_test(globals()[f"_{name}_worker"],
                          world_size=WORLD_SIZE)
            print(f"[PASS] moe_ep {name} ({WORLD_SIZE} ranks, "
                  f"{ROUNDS} rounds)")
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            failures.append((name, exc))
    if failures:
        sys.exit(1)
