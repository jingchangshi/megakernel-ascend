# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""TD collective communication op builders."""
from __future__ import annotations

from typing import Optional, Sequence, TYPE_CHECKING

import torch

from triton_dist.mega_triton_kernel.core.op_graph import MemoryPool
from ...tiling.ops.allreduce import ALLREDUCE_BLOCK_N
from .. import _checks

if TYPE_CHECKING:
    from ...tiling.selector import TilingOptions
    from ...tiling.types import TilingRequest


class TDCollectiveBuilderMixin:
    """TD collective communication op builders."""

    def make_all_gather(
        self,
        local: torch.Tensor,
        output: torch.Tensor,
        stage_shmem: Optional[torch.Tensor] = None,
        sync_shmem: Optional[torch.Tensor] = None,
        *,
        rank: Optional[int] = None,
        world_size: Optional[int] = None,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        BLOCK_M: Optional[int] = None,
        BLOCK_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Gather every rank's local[M, N] into output[M, N * WORLD_SIZE].

        Peer-major tiling: tile t serves peer ``t // reps`` and copies one row
        chunk of it, so tilecnt == world_size * reps. Every tile of a peer
        group owns the same output window (the full Shard
        ``output[:, pe*N:(pe+1)*N]``) and reads peer pe's staged buffer.
        Rank r's shard lands in ``output[:, r * N:(r + 1) * N]``. ``reps``
        fills the resident AIV budget (see all_gather_replication) and is 1
        when the shard has no spare rows. ``stage_shmem`` is symmetric of at
        least ``world_size * M * N`` elements. ``sync_shmem`` is a symmetric
        int32 flag area of at least ``(world_size + tilecnt) * 16`` words:
        world_size per-peer ready counters plus one generation epoch per
        tile. A reader waits for ``generation * world_size`` on its peer's
        counter, because each peer group's stager signals every peer once
        and there is one stager per group. Zero ``sync_shmem`` before the
        first launch; serialize rounds with a host barrier between
        ``run()`` calls, as allreduce does. world_size=1 is a local copy and
        does not touch the workspaces.

        Planned mode allocates the Triton kernel's symmetric stage and
        generation/counter workspaces directly.
        """
        rank = self._rank if rank is None else int(rank)
        world_size = self._world_size if world_size is None else int(world_size)
        if local.ndim != 2:
            raise ValueError(f"all_gather local must be 2D, got {tuple(local.shape)}")
        if self._memory_policy == "planned":
            m, n = map(int, local.shape)
            stage_shmem = self._comm_tensor(
                stage_shmem, "all_gather_stage", MemoryPool.ShmemRecyclable,
                shape=(world_size * m * n,), dtype=local.dtype,
                device=local.device)
            # Peer-major tiling: world_size ready counters plus one epoch slot
            # per tile, tilecnt == world_size * reps with reps <= intended
            # block dim. Size for that ceiling up front; the exact need is
            # re-checked against the resolved tilecnt after registration.
            sync_words = max(256, (world_size + world_size * self._intended_block_dim) * 16)
            sync_shmem = self._comm_tensor(
                sync_shmem, "all_gather_sync", MemoryPool.ShmemPersistent,
                shape=(sync_words,), dtype=torch.int32, device=local.device)
        if stage_shmem is None or sync_shmem is None:
            raise ValueError("external all_gather requires caller-allocated stage and sync workspaces")
        m, n = map(int, local.shape)
        # Peer-major with replication; no TILE_ROWS split.
        assert stage_shmem.dtype == local.dtype, (
            f"stage_shmem dtype must match local, got {stage_shmem.dtype} vs "
            f"{local.dtype}"
        )
        assert stage_shmem.numel() >= world_size * m * n, (
            f"stage_shmem needs >= world_size * M * N = {world_size * m * n} "
            f"elements, got {stage_shmem.numel()}"
        )
        assert (
            sync_shmem.dtype == torch.int32
        ), f"sync_shmem must be int32, got {sync_shmem.dtype}"
        assert sync_shmem.numel() >= world_size * 16, (
            f"sync_shmem needs >= world_size * 16 = "
            f"{world_size * 16} words for peer-ready counters, "
            f"got {sync_shmem.numel()}"
        )
        assert (
            local.is_contiguous()
            and output.is_contiguous()
            and stage_shmem.is_contiguous()
            and sync_shmem.is_contiguous()
        ), "all_gather requires contiguous local, output, stage_shmem and sync_shmem"
        assert (
            local.device == output.device
            and local.device == stage_shmem.device
            and local.device == sync_shmem.device
        ), (
            f"all_gather tensors must be on the same device, got "
            f"{local.device}, {output.device}, {stage_shmem.device}, "
            f"{sync_shmem.device}"
        )
        self._claim_comm_workspace(stage_shmem, "all_gather stage_shmem")
        self._claim_comm_workspace(sync_shmem, "all_gather sync_shmem")
        op_id = self._register_op(
            "all_gather",
            [[local, stage_shmem, sync_shmem], [output]],
            tiling=tiling,
            tiling_fields={
                "BLOCK_M": BLOCK_M,
                "BLOCK_N": BLOCK_N,
            },
            tiling_options=tiling_options,
            configs=configs,
            extra_params={"rank": rank, "world_size": world_size},
        )
        tilecnt = self.tiling_table()[op_id].tilecnt
        sync_need = (world_size + int(tilecnt)) * 16
        assert sync_shmem.numel() >= sync_need, (
            f"sync_shmem needs >= (world_size + tilecnt) * 16 = "
            f"{sync_need} words for resolved "
            f"tilecnt={tilecnt}, got {sync_shmem.numel()}"
        )
        return op_id

    def make_allreduce(self, input, output, stage_shmem=None, sync_shmem=None,
                       layer_id: int = 0, block_size: int | None = None) -> int:
        """BF16 sum with the planned source protocol or external fused windows."""
        planned = self._memory_policy == "planned"
        if block_size is None:
            block_size = ALLREDUCE_BLOCK_N
        if not planned:
            if stage_shmem is None or sync_shmem is None:
                raise ValueError("external allreduce requires caller-allocated stage and sync workspaces")
            return self._make_external_allreduce(input, output, stage_shmem, sync_shmem,
                                                 layer_id=layer_id, block_size=block_size)
        del layer_id
        assert input.shape == output.shape, f"allreduce io shape mismatch: {input.shape} vs {output.shape}"
        assert input.dtype == output.dtype == torch.bfloat16, (
            f"allreduce only supports bf16, got input={input.dtype}, output={output.dtype}")
        assert self._world_size >= 1
        n = input.numel()
        if n <= 0:
            raise ValueError("allreduce requires a nonempty input")
        del block_size
        budget = max(1, int(self._intended_block_dim))
        tilecnt = self._world_size
        if tilecnt > budget:
            raise ValueError(
                f"allreduce needs {tilecnt} co-resident rank tiles but the block "
                f"budget is {budget}")
        stage_shmem = self._comm_tensor(stage_shmem, "allreduce_stage", MemoryPool.ShmemRecyclable,
                                       shape=(n,), dtype=input.dtype, device=input.device)
        sync_words = (self._world_size + tilecnt) * 16
        sync_shmem = self._comm_tensor(sync_shmem, "allreduce_sync", MemoryPool.ShmemPersistent,
                                      shape=(sync_words,), dtype=torch.int32, device=input.device)
        assert stage_shmem.dtype == torch.bfloat16, f"stage_shmem must be bf16, got {stage_shmem.dtype}"
        assert stage_shmem.numel() >= n, (
            f"stage_shmem needs >= numel = {n} elements, "
            f"got {stage_shmem.numel()}")
        assert sync_shmem.dtype == torch.int32, f"sync_shmem must be int32, got {sync_shmem.dtype}"
        assert sync_shmem.numel() >= sync_words, (
            f"sync_shmem needs >= {sync_words} words, got {sync_shmem.numel()}")
        assert input.is_contiguous() and output.is_contiguous() and \
            stage_shmem.is_contiguous() and sync_shmem.is_contiguous(), \
            "allreduce requires contiguous input, output, stage_shmem and sync_shmem"
        _checks._assert_same_npu("allreduce", [input, output, stage_shmem, sync_shmem])
        self._claim_comm_workspace(stage_shmem, "allreduce stage_shmem")
        self._claim_comm_workspace(sync_shmem, "allreduce sync_shmem")
        return self._register_op(
            "allreduce", [[input, stage_shmem, sync_shmem], [output]],
            extra_params={"world_size": self._world_size},
        )

    def _make_external_allreduce(self, input, output, stage_shmem, sync_shmem,
                       layer_id: int = 0, block_size: int = ALLREDUCE_BLOCK_N) -> int:
        """Fused one-shot allreduce: each tile pushes, waits, then reduces one window.

        One op registers ``tilecnt`` co-resident tiles. Tile j pushes its own
        ``TILE_N`` slice of ``input`` to every card's stage row ``rank``,
        waits only for window j from every peer, then reduces window j. The
        copy of one window overlaps the Add of every other window, so no
        op-level fence is needed.

        ``tilecnt`` is capped at the resident block budget: every tile must
        be co-resident, otherwise a waiting tile can starve its peer's
        publisher and deadlock. Larger tensors therefore grow ``TILE_N``
        instead of oversubscribing the block pool.

        ``input`` is any regular local bf16 tensor. ``stage_shmem`` is a
        symmetric bf16 tensor of at least ``numel(input)`` elements:
        each card holds its own local copy. ``sync_shmem`` is a symmetric int32 area of at
        least ``(world_size + tilecnt) * 16`` words: one ready flag per source
        rank followed by one generation epoch per window, matching the vendor
        sync layout. Zero it before the first launch and serialize rounds with
        the caller's host barrier, as the vendor harness does.
        """
        del layer_id
        assert input.shape == output.shape, f"allreduce io shape mismatch: {input.shape} vs {output.shape}"
        assert input.dtype == torch.bfloat16 and output.dtype == torch.bfloat16, (
            f"allreduce expects bf16 io (kernel casts to tl.bfloat16, "
            f"vendor all_reduce uses bfloat16), got input={input.dtype} "
            f"output={output.dtype}")
        assert self._world_size >= 1
        n = input.numel()
        del block_size
        if n <= 0:
            raise ValueError("allreduce needs nonempty input")
        budget = max(1, int(self._intended_block_dim))
        tilecnt = self._world_size
        if tilecnt > budget:
            raise ValueError(
                f"allreduce needs {tilecnt} co-resident rank tiles but the block "
                f"budget is {budget}")
        assert stage_shmem.dtype == torch.bfloat16, (
            f"stage_shmem must be bf16, got {stage_shmem.dtype}")
        assert stage_shmem.numel() >= n, (
            f"stage_shmem needs >= numel = {n} elements, "
            f"got {stage_shmem.numel()}")
        assert sync_shmem.dtype == torch.int32, (
            f"sync_shmem must be int32, got {sync_shmem.dtype}")
        sync_words = (self._world_size + tilecnt) * 16
        assert sync_shmem.numel() >= sync_words, (
            f"sync_shmem needs >= (world_size + tilecnt) * 16 = "
            f"{sync_words} words, got {sync_shmem.numel()}")
        assert input.is_contiguous() and output.is_contiguous() and \
            stage_shmem.is_contiguous() and sync_shmem.is_contiguous(), \
            "allreduce requires contiguous input, output, stage_shmem and sync_shmem"
        _checks._assert_same_npu(
            "allreduce", [input, output, stage_shmem, sync_shmem])
        self._claim_comm_workspace(stage_shmem, "allreduce stage_shmem")
        self._claim_comm_workspace(sync_shmem, "allreduce sync_shmem")
        return self._register_op(
            "allreduce",
            [[input, stage_shmem, sync_shmem], [output]],
            extra_params={"world_size": self._world_size},
        )


__all__ = ["TDCollectiveBuilderMixin"]
