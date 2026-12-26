# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""AscendC MoE routing and collective communication op builders."""
from __future__ import annotations

from typing import Optional, Sequence, TYPE_CHECKING

import torch

from triton_dist.mega_triton_kernel.core.op_graph import MemoryPool
from ...memory import TensorRef
from ...shmem import collective_flag_words
from .. import _checks

if TYPE_CHECKING:
    from ...tiling.selector import TilingOptions
    from ...tiling.types import TilingRequest


class AscendCMoECollectiveBuilderMixin:
    """AscendC MoE routing and collective communication op builders."""

    def make_ascendc_moe_gating_topk(
        self,
        x: torch.Tensor,
        bias: torch.Tensor,
        workspace: torch.Tensor,
        y: torch.Tensor,
        expert_idx: torch.Tensor,
        out: torch.Tensor,
        k: int = 8,
        renorm: Optional[int] = None,
        add_bias: Optional[int] = None,
        layer_id: int = 0,
        op_name: str = "ascendc_moe_gating_topk",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route MoE gating topk (moe_gating_topk_impl device
        entry): x [M,E] F32 logits -> y/expert_idx [M,k], out [M,E]."""
        del layer_id
        assert x.ndim == 2 and out.shape == x.shape
        assert y.shape == expert_idx.shape == (x.shape[0], k)
        extra = {"k": int(k)}
        attrs = dict(extra)
        if renorm is not None:
            extra["renorm"] = attrs["renorm"] = int(renorm)
        if add_bias is not None:
            extra["addBias"] = attrs["addBias"] = int(add_bias)
        tiling_data = self._ascendc_tiling(
            "moe_gating_topk", [x, bias, workspace], [y, expert_idx, out],
            attrs=attrs)
        assert all(t.is_contiguous() for t in (x, bias, workspace, y, expert_idx, out))
        return self._register_op(
            "ascendc_moe_gating_topk", [[x, bias, workspace],
                                        [y, expert_idx, out]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.perCoreRowCount)},
            tiling_options=tiling_options, configs=configs,
            extra_params=extra)

    def make_ascendc_moe_sort_expertidx_and_token_count(
        self,
        expert_idx: torch.Tensor,
        sort_expert_and_token_count: torch.Tensor,
        expanded_row_idx: torch.Tensor,
        expert_tokens_count_or_cumsum: torch.Tensor,
        active_experts: torch.Tensor,
        num_experts: Optional[int] = None,
        layer_id: int = 0,
        op_name: str = "ascendc_moe_sort_expertidx_and_token_count",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route MoE sort (single tile, vendor coreNum=1)."""
        del layer_id
        assert expert_idx.ndim == 2
        assert expanded_row_idx.numel() == expert_idx.numel()
        if num_experts is None:
            num_experts = active_experts.numel() - 1
        extra = {"num_experts": int(num_experts)}
        tiling_data = self._ascendc_tiling(
            "moe_sort_expertidx_and_token_count", [expert_idx],
            [sort_expert_and_token_count, expanded_row_idx,
             expert_tokens_count_or_cumsum, active_experts],
            attrs=dict(extra))
        assert all(t.is_contiguous() for t in (expert_idx, sort_expert_and_token_count, expanded_row_idx, expert_tokens_count_or_cumsum, active_experts))
        return self._register_op(
            "ascendc_moe_sort_expertidx_and_token_count",
            [[expert_idx], [sort_expert_and_token_count, expanded_row_idx,
                            expert_tokens_count_or_cumsum, active_experts]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.activeNum)},
            tiling_options=tiling_options, configs=configs,
            extra_params=extra)

    def make_ascendc_moe_init_routing_v3(
        self,
        x: torch.Tensor,
        expert_idx: torch.Tensor,
        expanded_row_idx: torch.Tensor,
        sort_expert_and_token_count: torch.Tensor,
        expanded_x: torch.Tensor,
        expanded_scale: torch.Tensor,
        num_experts: int,
        layer_id: int = 0,
        op_name: str = "ascendc_moe_init_routing_v3",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route MoE gather-out + MX quant (moe_init_routing_v3_impl
        device entry): expanded_x [n*k, cols] FP8, expanded_scale E8M0."""
        del layer_id
        assert x.ndim == 2 and expert_idx.ndim == 2
        assert expanded_x.shape == (expert_idx.numel(), x.shape[1])
        extra = {"num_experts": int(num_experts)}
        tiling_data = self._ascendc_tiling(
            "moe_init_routing_v3",
            [x, expert_idx, expanded_row_idx, sort_expert_and_token_count],
            [expanded_x, expanded_scale],
            attrs=dict(extra))
        assert all(t.is_contiguous() for t in (x, expert_idx, expanded_row_idx, sort_expert_and_token_count, expanded_x, expanded_scale))
        return self._register_op(
            "ascendc_moe_init_routing_v3",
            [[x, expert_idx, expanded_row_idx, sort_expert_and_token_count],
             [expanded_x, expanded_scale]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={
                "TILE_ROWS": int(
                    tiling_data.gor_perCoreIndicesElements)},
            tiling_options=tiling_options, configs=configs,
            extra_params=extra)

    def make_ascendc_moe_finalize_routing_v2(
        self,
        expanded_x: torch.Tensor,
        expanded_row_idx: torch.Tensor,
        skip1: torch.Tensor,
        skip2: torch.Tensor,
        bias: torch.Tensor,
        scales: torch.Tensor,
        expert_idx: torch.Tensor,
        user_ws: torch.Tensor,
        y: torch.Tensor,
        skip2_is_null: int = 1,
        bias_is_null: int = 1,
        round_routed_before_skip: int = 0,
        layer_id: int = 0,
        op_name: str = "ascendc_moe_finalize_routing_v2",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route MoE finalize routing (moe_finalize_routing_v2_impl
        device entry). The tiling ext queries the ACL core count through
        weak fallback stubs (20 cores) unless real symbols are linked."""
        del layer_id
        assert y.ndim == 2 and expanded_row_idx.ndim == 1
        extra = {"skip2_is_null": int(skip2_is_null),
                 "bias_is_null": int(bias_is_null),
                 "round_routed_before_skip": int(round_routed_before_skip)}
        tiling_data = self._ascendc_tiling(
            "moe_finalize_routing_v2",
            [expanded_x, expanded_row_idx, skip1, skip2, bias, scales,
             expert_idx, user_ws],
            [y], attrs=extra)
        assert all(t.is_contiguous() for t in (expanded_x, expanded_row_idx, skip1, skip2, bias, scales, expert_idx, user_ws, y))
        return self._register_op(
            "ascendc_moe_finalize_routing_v2",
            [[expanded_x, expanded_row_idx, skip1, skip2, bias, scales,
              expert_idx, user_ws], [y]],
            wire_op_name=op_name, tiling=tiling,
            tiling_fields={"TILE_ROWS": int(tiling_data.normalCoreHandleNum)},
            tiling_options=tiling_options, configs=configs,
            extra_params=extra)

    def make_ascendc_all_gather(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        shmem_buf: Optional[torch.Tensor] = None,
        rank: Optional[int] = None,
        rank_size: Optional[int] = None,
        layer_id: int = 0,
        op_name: str = "ascendc_all_gather",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
        rank_carrier: Optional[torch.Tensor] = None,
        *, sync_shmem: Optional[torch.Tensor] = None,
    ) -> int:
        """AscendC-route all_gather (all_gather_kernel_impl device
        entry): y = concat of every rank's x along dim 1, token-major
        (y[t, r*n + j] = rank r's x[t, j]).

        In planned mode the combined workspace is declared automatically. Both
        planned and external mode use the vendor bitcode ABI, so shmem_buf is
        the symmetric staging workspace.
        The kernel stages x's bytes at the buffer base and keeps its sync
        flags at byte offset 99 MiB (vendor AG_MB_SIZE layout), so the
        buffer must be at least 100 MiB and x itself at most 99 MiB --
        a larger x overruns the flag area and the flag waits can hang.
        shmem_buf's dtype is irrelevant (byte-level staging); x and y must
        share one dtype and, with shmem_buf, be contiguous (the kernel
        counts bytes off x and copies linearly). The same shmem_buf cannot
        be reused by another collective in this graph. One tile
        per rank (tilecnt = rank_size), tile i gathers rank i. The ios
        slot 1 (allgather_ranks) is a vendor ABI shape-carrier the kernel
        never reads; callers may provide it for metadata-only graph capture,
        otherwise it is allocated here for a real NPU call.
        """
        del layer_id
        managed = self._memory_policy == "planned"
        if managed:
            if sync_shmem is not None:
                raise ValueError("AscendC all_gather keeps flags inside shmem_buf, not sync_shmem")
            shmem_buf = self._comm_tensor(
                shmem_buf, "source_all_gather_workspace", MemoryPool.ShmemRecyclable,
                shape=(100 * 1024 * 1024,), dtype=torch.uint8, device=x.device)
        if rank is None:
            rank = self._rank
        if rank_size is None:
            rank_size = self._world_size
        if not 0 <= rank < rank_size or (self._memory_policy == "planned" and (rank, rank_size) != (self._rank, self._world_size)):
            raise ValueError("all_gather rank/world_size must match the planned builder")
        if shmem_buf is None or sync_shmem is not None:
            raise ValueError("external AscendC all_gather requires its legacy combined shmem_buf")
        assert x.ndim == 2 and y.ndim == 2
        assert y.shape[0] == x.shape[0]
        assert y.shape[1] == x.shape[1] * rank_size
        assert x.dtype == y.dtype, (
            f"all_gather requires matching x/y dtypes, got {x.dtype} vs "
            f"{y.dtype}: the kernel computes byte counts off x and copies "
            f"linearly, so a dtype mismatch overruns or scrambles y")
        assert x.is_contiguous() and y.is_contiguous() and \
            shmem_buf.is_contiguous(), (
                "all_gather requires contiguous x, y and shmem_buf: the "
                "kernel copies bytes linearly")
        assert shmem_buf.numel() * shmem_buf.element_size() >= \
            100 * 1024 * 1024, (
                "all_gather shmem_buf needs >= 100 MiB: the kernel stages "
                "one rank's data at the base and keeps sync flags at the "
                "99 MiB offset (vendor AG_MB_SIZE layout)")
        assert x.numel() * x.element_size() <= 99 * 1024 * 1024, (
            "all_gather x must be <= 99 MiB: the kernel stages x at the "
            "shmem_buf base, so a larger x overruns the sync flags at the "
            "99 MiB offset and the flag waits can hang")
        if rank_carrier is None:
            if managed:
                rank_carrier = TensorRef(f"all_gather_rank_carrier_{len(self._graph._nodes)}",
                                        (rank_size,), torch.bfloat16, x.device, self._graph.token)
            else:
                rank_carrier = self._allocate_tensor(
                    (rank_size,), torch.bfloat16, x.device,
                    name="all_gather.rank_carrier")
        elif rank_carrier.shape != (rank_size,) or rank_carrier.dtype != torch.bfloat16:
            raise ValueError(
                "all_gather rank_carrier must be BF16 with shape "
                f"({rank_size},)"
            )
        _checks._assert_same_npu("ascendc_all_gather", [x, y, shmem_buf, rank_carrier])
        self._claim_comm_workspace(shmem_buf, "all_gather shmem_buf")
        allgather_ranks = rank_carrier
        attrs = {"rank": int(rank), "rank_size": int(rank_size)}
        # Make-time ext call for early validation only: the contract has no
        # TILE_ROWS member to pin (the tile axis is the rank index).
        self._ascendc_tiling(
            "all_gather", [x, allgather_ranks], [y], attrs=attrs)
        return self._register_op(
            "ascendc_all_gather", [[x, allgather_ranks], [y, shmem_buf]],
            wire_op_name=op_name, tiling=tiling,
            tiling_options=tiling_options, configs=configs,
            extra_params=attrs)

    def make_ascendc_all_reduce(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        stage_shmem: Optional[torch.Tensor] = None,
        sync_shmem: Optional[torch.Tensor] = None,
        rank: Optional[int] = None,
        rank_size: Optional[int] = None,
        layer_id: int = 0,
        op_name: str = "ascendc_all_reduce",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """BF16 sum through the A5 AscendC route, with one tile per rank.

        Planned mode creates an input-sized ShmemRecyclable stage and 256
        int32 ShmemPersistent flags when omitted. The ordinary AscendC
        all_reduce ABI is used in both planned and external mode. External
        mode keeps the vendor bitcode/tiling, caller stage and >=256-int32
        flag ABI.
        """
        del layer_id
        if rank is None:
            rank = self._rank
        if rank_size is None:
            rank_size = self._world_size
        planned = self._memory_policy == "planned"
        if planned and (rank, rank_size) != (self._rank, self._world_size):
            raise ValueError("all_reduce rank/world_size must match the planned builder")
        if planned:
            stage_shmem = self._comm_tensor(stage_shmem, "all_reduce_stage", MemoryPool.ShmemRecyclable,
                                            shape=x.shape, dtype=x.dtype, device=x.device)
            sync_shmem = self._comm_tensor(sync_shmem, "all_reduce_sync", MemoryPool.ShmemPersistent,
                                           shape=(collective_flag_words(rank_size),), dtype=torch.int32, device=x.device)
            # This route reuses the shared stage across collectives but has no
            # read-done join. A fast rank may therefore overwrite the stage
            # while a slower peer is still reading it. This is a deliberate
            # performance/memory tradeoff, not a formal lifetime guarantee.
        if stage_shmem is None or sync_shmem is None:
            raise ValueError("external all_reduce requires caller-allocated stage and sync workspaces")
        assert x.ndim == 2 and y.shape == x.shape
        assert x.dtype == torch.bfloat16 and y.dtype == torch.bfloat16
        assert stage_shmem.shape == x.shape and \
            stage_shmem.dtype == torch.bfloat16
        assert sync_shmem.dtype == torch.int32 and sync_shmem.numel() >= 256
        assert 1 <= rank_size <= 8, (
            "all_reduce rank_size must be in [1, 8]: the sync flag layout "
            "is sized for the vendor kMaxRank=8")
        assert 0 <= rank < rank_size, (
            f"all_reduce rank {rank} out of range [0, {rank_size})")
        # The vendor one-shot partitioner truncates len/rank_size when the
        # row count is smaller than rank_size. Reject shapes whose tail would
        # be dropped instead of returning a partially reduced output.
        if int(x.shape[0]) < rank_size and x.numel() % rank_size:
            raise ValueError(
                "AscendC all_reduce cannot cover the tail when rows < "
                f"rank_size: shape={tuple(x.shape)}, rank_size={rank_size}, "
                f"numel={x.numel()}; pad the row or use TD all_reduce")
        assert x.is_contiguous() and y.is_contiguous() and \
            stage_shmem.is_contiguous() and sync_shmem.is_contiguous(), (
                "all_reduce requires contiguous x, y, stage_shmem and "
                "sync_shmem: the kernel stages and signals linearly")
        _checks._assert_same_npu(
            "ascendc_all_reduce", [x, y, stage_shmem, sync_shmem])
        self._claim_comm_workspace(stage_shmem, "all_reduce stage_shmem")
        self._claim_comm_workspace(sync_shmem, "all_reduce sync_shmem")
        attrs = {"rank": int(rank), "rank_size": int(rank_size), "planned_collective": planned}
        # Make-time ext call for early validation only: the contract has no
        # TILE_ROWS member to pin (the tile axis is the chunk index).
        if not planned:
            self._ascendc_tiling("all_reduce", [x], [y], attrs=attrs)
        return self._register_op(
            "ascendc_all_reduce", [[x], [y, stage_shmem, sync_shmem]],
            wire_op_name=op_name, tiling=tiling,
            tiling_options=tiling_options, configs=configs,
            extra_params=attrs)

    def make_ascendc_moe_metadata_exchange(
        self,
        local_expert_cumsum: torch.Tensor,
        expert_cumsum_matrix: torch.Tensor,
        comm_shmem: torch.Tensor,
        rank: Optional[int] = None,
        rank_size: Optional[int] = None,
        global_expert_num: Optional[int] = None,
        layer_id: int = 0,
        op_name: str = "ascendc_moe_metadata_exchange",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route EP cumsum all-to-all (moe_metadata_exchange_impl
        bitcode entry): gathers every rank's local expert cumsum into the
        [global_expert_num, rank_size] matrix.

        comm_shmem is the symmetric U8 workspace (>= vendor kSyncBytes =
        4 * 8 * 16 int32 words; EP ops share one stage slot and must not
        overlap any other collective's workspace).
        """
        del layer_id
        if rank is None:
            rank = self._rank
        if rank_size is None:
            rank_size = self._world_size
        if global_expert_num is None:
            global_expert_num = int(local_expert_cumsum.numel())
        if self._memory_policy == "planned":
            comm_shmem = self._comm_tensor(
                comm_shmem, "moe_ep_comm", MemoryPool.ShmemRecyclable,
                shape=comm_shmem.shape, dtype=comm_shmem.dtype,
                device=comm_shmem.device)
        assert local_expert_cumsum.ndim == 1
        assert local_expert_cumsum.dtype == torch.int64
        assert expert_cumsum_matrix.dtype == torch.int64
        assert tuple(expert_cumsum_matrix.shape) == (
            int(global_expert_num), int(rank_size)), (
            f"expert_cumsum_matrix must be [{global_expert_num}, "
            f"{rank_size}], got {tuple(expert_cumsum_matrix.shape)}")
        assert comm_shmem.dtype == torch.uint8
        assert 1 <= rank_size <= 8, (
            "moe_metadata_exchange rank_size must be in [1, 8]: the sync "
            "flag layout is sized for the vendor kMaxRankSize=8")
        assert 0 <= rank < rank_size
        assert global_expert_num % rank_size == 0, (
            "global_expert_num must be divisible by rank_size")
        assert local_expert_cumsum.numel() == global_expert_num, (
            "local_expert_cumsum length must equal global_expert_num "
            "(the vendor single-tile exchange fills the whole matrix)")
        assert comm_shmem.numel() >= 2048, (
            "comm_shmem needs >= vendor kSyncBytes = 4 * 8 * 16 int32 "
            "words = 2048 bytes")
        assert all(t.is_contiguous() for t in (
            local_expert_cumsum, expert_cumsum_matrix, comm_shmem))
        _checks._assert_same_npu("ascendc_moe_metadata_exchange",
                        [local_expert_cumsum, expert_cumsum_matrix,
                         comm_shmem])
        # No _claim_comm_workspace: the vendor EP protocol aliases ALL EP
        # ops onto one shared stage slot (moe_ep_workspace.h), carrying
        # epochs across ops/layers; claiming would reject the shared slot.
        attrs = {"rank": int(rank), "rank_size": int(rank_size),
                 "global_expert_num": int(global_expert_num)}
        self._ascendc_tiling("moe_metadata_exchange",
                             [local_expert_cumsum],
                             [expert_cumsum_matrix, comm_shmem], attrs=attrs)
        return self._register_op(
            "ascendc_moe_metadata_exchange",
            [[local_expert_cumsum], [expert_cumsum_matrix, comm_shmem]],
            wire_op_name=op_name, tiling=tiling,
            tiling_options=tiling_options, configs=configs,
            extra_params=attrs)

    def make_ascendc_moe_dispatch(
        self,
        expanded_x: torch.Tensor,
        expanded_scale: torch.Tensor,
        expert_cumsum_matrix: torch.Tensor,
        recv_x: torch.Tensor,
        recv_scale: torch.Tensor,
        local_expert_cumsum: torch.Tensor,
        local_active_experts: torch.Tensor,
        comm_shmem: torch.Tensor,
        rank: Optional[int] = None,
        rank_size: Optional[int] = None,
        global_expert_num: Optional[int] = None,
        layer_id: int = 0,
        op_name: str = "ascendc_moe_dispatch",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route EP dispatch (moe_dispatch_impl bitcode entry):
        exchanges this rank's expanded activations with every peer and
        rewrites them into local-expert row order.

        recv_x/recv_scale are sized for the conservative receive capacity
        (sendRows * rankSize); local_expert_cumsum (I64,
        global_expert_num/rank_size) and local_active_experts (I32, +1)
        mirror the moe_sort outputs for the local expert window.
        comm_shmem is the symmetric U8 workspace: >= kSyncBytes + the
        64-byte-aligned X payload + the scale payload.
        """
        del layer_id
        if rank is None:
            rank = self._rank
        if rank_size is None:
            rank_size = self._world_size
        if global_expert_num is None:
            global_expert_num = int(expert_cumsum_matrix.shape[0])
        if self._memory_policy == "planned":
            comm_shmem = self._comm_tensor(
                comm_shmem, "moe_ep_comm", MemoryPool.ShmemRecyclable,
                shape=comm_shmem.shape, dtype=comm_shmem.dtype,
                device=comm_shmem.device)
        send_rows, hidden = int(expanded_x.shape[0]), int(expanded_x.shape[1])
        assert expanded_x.ndim == 2 and expanded_scale.ndim == 3
        assert expanded_x.dtype == torch.float8_e4m3fn
        assert expanded_scale.dtype == torch.float8_e8m0fnu
        assert expert_cumsum_matrix.dtype == torch.int64
        assert tuple(expert_cumsum_matrix.shape) == (
            int(global_expert_num), int(rank_size))
        assert tuple(expanded_scale.shape) == (
            send_rows, hidden // 64, 2), (
            f"expanded_scale must be [{send_rows}, {hidden // 64}, 2], "
            f"got {tuple(expanded_scale.shape)}")
        assert recv_x.dtype == torch.float8_e4m3fn
        assert recv_scale.dtype == torch.float8_e8m0fnu
        assert local_expert_cumsum.dtype == torch.int64
        assert local_active_experts.dtype == torch.int32
        local_experts = int(global_expert_num) // int(rank_size)
        assert recv_x.shape[0] >= send_rows * int(rank_size)
        assert local_expert_cumsum.numel() == local_experts
        assert local_active_experts.numel() == local_experts + 1
        assert comm_shmem.dtype == torch.uint8
        assert 1 <= rank_size <= 8 and 0 <= rank < rank_size
        assert global_expert_num % rank_size == 0
        x_bytes = send_rows * hidden
        aligned_x = (x_bytes + 63) // 64 * 64
        scale_bytes = send_rows * (hidden // 64) * 2
        assert comm_shmem.numel() >= 2048 + aligned_x + scale_bytes, (
            f"comm_shmem needs >= 2048 + {aligned_x} + {scale_bytes} bytes")
        assert all(t.is_contiguous() for t in (
            expanded_x, expanded_scale, expert_cumsum_matrix, recv_x,
            recv_scale, local_expert_cumsum, local_active_experts,
            comm_shmem))
        _checks._assert_same_npu("ascendc_moe_dispatch",
                        [expanded_x, expanded_scale,
                         expert_cumsum_matrix, recv_x, recv_scale,
                         local_expert_cumsum, local_active_experts,
                         comm_shmem])
        # No _claim_comm_workspace: the vendor EP protocol aliases ALL EP
        # ops onto one shared stage slot (moe_ep_workspace.h).
        attrs = {"rank": int(rank), "rank_size": int(rank_size),
                 "global_expert_num": int(global_expert_num)}
        self._ascendc_tiling(
            "moe_dispatch",
            [expanded_x, expanded_scale, expert_cumsum_matrix],
            [recv_x, recv_scale, local_expert_cumsum, local_active_experts,
             comm_shmem], attrs=attrs)
        return self._register_op(
            "ascendc_moe_dispatch",
            [[expanded_x, expanded_scale, expert_cumsum_matrix],
             [recv_x, recv_scale, local_expert_cumsum, local_active_experts,
              comm_shmem]],
            wire_op_name=op_name, tiling=tiling,
            tiling_options=tiling_options, configs=configs,
            extra_params=attrs)

    def make_ascendc_moe_combine(
        self,
        local_expert_output: torch.Tensor,
        expert_cumsum_matrix: torch.Tensor,
        returned_output: torch.Tensor,
        comm_shmem: torch.Tensor,
        rank: Optional[int] = None,
        rank_size: Optional[int] = None,
        global_expert_num: Optional[int] = None,
        layer_id: int = 0,
        op_name: str = "ascendc_moe_combine",
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """AscendC-route EP combine (moe_combine_impl bitcode entry):
        returns every rank's local-expert output rows to their home rank
        and rewrites them into token order.

        local_expert_output is the [recvCapacityRows, H] BF16 window the
        dispatch filled; returned_output is [sendRows, H] BF16. One tile
        per peer rank.
        """
        del layer_id
        if rank is None:
            rank = self._rank
        if rank_size is None:
            rank_size = self._world_size
        if global_expert_num is None:
            global_expert_num = int(expert_cumsum_matrix.shape[0])
        if self._memory_policy == "planned":
            comm_shmem = self._comm_tensor(
                comm_shmem, "moe_ep_comm", MemoryPool.ShmemRecyclable,
                shape=comm_shmem.shape, dtype=comm_shmem.dtype,
                device=comm_shmem.device)
        capacity_rows, hidden = (int(local_expert_output.shape[0]),
                                 int(local_expert_output.shape[1]))
        assert local_expert_output.ndim == 2
        assert local_expert_output.dtype == torch.bfloat16
        assert expert_cumsum_matrix.dtype == torch.int64
        assert tuple(expert_cumsum_matrix.shape) == (
            int(global_expert_num), int(rank_size))
        assert returned_output.dtype == torch.bfloat16
        assert returned_output.shape[1] == hidden
        assert returned_output.shape[0] * int(rank_size) == capacity_rows, (
            "local_expert_output rows must be sendRows * rank_size")
        assert comm_shmem.dtype == torch.uint8
        assert 1 <= rank_size <= 8 and 0 <= rank < rank_size
        assert global_expert_num % rank_size == 0
        send_rows = capacity_rows // int(rank_size)
        assert comm_shmem.numel() >= 2048 + send_rows * hidden * 2, (
            "comm_shmem needs >= 2048 + sendRows * hidden * sizeof(bf16) "
            "bytes (vendor schema)")
        assert all(t.is_contiguous() for t in (
            local_expert_output, expert_cumsum_matrix, returned_output,
            comm_shmem))
        _checks._assert_same_npu("ascendc_moe_combine",
                        [local_expert_output, expert_cumsum_matrix,
                         returned_output, comm_shmem])
        # No _claim_comm_workspace: the vendor EP protocol aliases ALL EP
        # ops onto one shared stage slot (moe_ep_workspace.h).
        attrs = {"rank": int(rank), "rank_size": int(rank_size),
                 "global_expert_num": int(global_expert_num)}
        self._ascendc_tiling(
            "moe_combine", [local_expert_output, expert_cumsum_matrix],
            [returned_output, comm_shmem], attrs=attrs)
        return self._register_op(
            "ascendc_moe_combine",
            [[local_expert_output, expert_cumsum_matrix],
             [returned_output, comm_shmem]],
            wire_op_name=op_name, tiling=tiling,
            tiling_options=tiling_options, configs=configs,
            extra_params=attrs)


__all__ = ["AscendCMoECollectiveBuilderMixin"]
