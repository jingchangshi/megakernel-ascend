# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for A8W4 MX batchmatmul."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

import torch

from ..types import (
    PackedLayout,
    ResourceEstimate,
    RuntimeTiling,
    TileFootprint,
    TilingContract,
    WorkEstimate,
    cdiv,
)
from ._base import FixedInnerBlockSpec


BATCHMATMUL_A8W4_MX_V1 = TilingContract(
    packed_layout=PackedLayout(fields=(
        "BATCH", "M", "N", "K", "K_PAD", "N_PAD", "SCALE_K",
        "TILE_M", "TILE_N", "NUM_TILES_M", "NUM_TILES_N",
    )),
    inner_block_fields=frozenset({
        "BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K",
    }),
    tile_geometry_fields=frozenset({"TILE_M", "TILE_N"}),
)


@dataclass(frozen=True)
class BatchMatmulSpec(FixedInnerBlockSpec):
    key = "batchmatmul.a8w4_mx"
    policy_version = "v1"
    contract = BATCHMATMUL_A8W4_MX_V1
    engine = "aic"
    buffer_depths = MappingProxyType({"l1": 2, "l0a": 2, "l0b": 2, "l0c": 1})
    default_configs = (
        MappingProxyType({"TILE_M": 16, "TILE_N": 64}),
    )
    fixed_inner_block = MappingProxyType({
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 32,
        "BLOCK_SIZE_K": 64,
    })

    @staticmethod
    def validate_inputs(a, b, mx_scale_a, mx_scale_b, output):
        """Validate shapes, packed storage, MX scales and contiguous tensors."""
        if a.ndim != 3 or output.ndim != 3:
            raise ValueError("batchmatmul expects A and output to be rank 3")
        batch, m, k = (int(x) for x in a.shape)
        if int(output.shape[0]) != batch or int(output.shape[1]) != m:
            raise ValueError("batchmatmul output must have shape [B,M,N]")
        n = int(output.shape[2])
        if batch <= 0 or m <= 0 or n <= 0 or k <= 0:
            raise ValueError("batchmatmul dimensions must be positive")
        if k % 2:
            raise ValueError("batchmatmul requires an even K for packed FP4")

        a_dtype = str(a.dtype).lower()
        if a_dtype != "torch.float8_e4m3fn":
            raise TypeError("batchmatmul A must use torch.float8_e4m3fn")
        if b.dtype != torch.uint8:
            raise TypeError("batchmatmul packed B must be uint8")
        if output.dtype != torch.bfloat16:
            raise TypeError("batchmatmul output must be bfloat16")
        for name, scale in (("mx_scale_a", mx_scale_a),
                            ("mx_scale_b", mx_scale_b)):
            scale_dtype = str(scale.dtype).lower()
            if scale.dtype != torch.uint8 and "float8_e8m0" not in scale_dtype:
                raise TypeError(f"{name} must contain raw E8M0 bytes")

        k_pad = cdiv(k, 32) * 32
        n_pad = cdiv(n, 16) * 16
        expected_b_bytes = batch * k_pad * n_pad // 2
        if b.numel() != expected_b_bytes:
            raise ValueError(
                "packed B must contain exactly "
                f"B*roundup(K,32)*roundup(N,16)/2={expected_b_bytes} bytes")
        scale_k = cdiv(k, 64) * 2
        if tuple(mx_scale_a.shape) != (batch, m, scale_k):
            raise ValueError("mx_scale_a must be [B,M,ceil(K/64)*2]")
        if tuple(mx_scale_b.shape) != (batch, n, scale_k):
            raise ValueError("mx_scale_b must be [B,N,ceil(K/64)*2]")

        tensors = (a, b, mx_scale_a, mx_scale_b, output)
        if not all(tensor.is_contiguous() for tensor in tensors):
            raise ValueError("batchmatmul requires contiguous tensors")
        if len({tensor.device for tensor in tensors}) != 1:
            raise ValueError("all batchmatmul tensors must share one device")
        # Output writes must not clobber operands still read by other tiles.
        output_start = output.data_ptr()
        output_end = output_start + output.numel() * output.element_size()
        for name, tensor in zip(("a", "b", "mx_scale_a", "mx_scale_b"), tensors[:-1]):
            start = tensor.data_ptr()
            end = start + tensor.numel() * tensor.element_size()
            if output_start < end and start < output_end:
                raise ValueError(f"batchmatmul output must not overlap {name}")
        return batch, m, n, k, k_pad, n_pad, scale_k

    def _shape(self, problem):
        if len(problem.inputs) != 4 or len(problem.outputs) != 1:
            raise ValueError("batchmatmul expects four inputs and one output")
        return self.validate_inputs(*problem.inputs, problem.outputs[0])

    def _default_geometry(self, problem):
        del problem
        return {"TILE_M": 16, "TILE_N": 64}

    def _geometry_candidates(self, problem, inner_block):
        del problem, inner_block
        return (
            {"TILE_M": tile_m, "TILE_N": tile_n}
            for tile_m, tile_n in (
                (16, 32), (16, 64), (16, 128),
                (32, 32), (32, 64), (64, 64),
            )
        )

    def resolve(self, problem, selection):
        batch, m, n, k, k_pad, n_pad, scale_k = self._shape(problem)
        bm = int(selection.inner_block["BLOCK_SIZE_M"])
        bn = int(selection.inner_block["BLOCK_SIZE_N"])
        bk = int(selection.inner_block["BLOCK_SIZE_K"])
        tile_m = int(selection.tile_geometry["TILE_M"])
        tile_n = int(selection.tile_geometry["TILE_N"])
        if tile_m <= 0 or tile_m % bm:
            raise ValueError(f"TILE_M must be a positive multiple of {bm}")
        if tile_n <= 0 or tile_n % bn:
            raise ValueError(f"TILE_N must be a positive multiple of {bn}")
        if bm != 16 or bn != 32 or bk != 64:
            raise ValueError("MX Cube batchmatmul requires BLOCK_SIZE_M/N/K=16/32/64")
        num_tiles_m = cdiv(m, tile_m)
        num_tiles_n = cdiv(n, tile_n)
        tilecnt = batch * num_tiles_m * num_tiles_n
        return RuntimeTiling(
            args={
                "BATCH": batch, "M": m, "N": n, "K": k,
                "K_PAD": k_pad, "N_PAD": n_pad, "SCALE_K": scale_k,
                "TILE_M": tile_m, "TILE_N": tile_n,
                "NUM_TILES_M": num_tiles_m,
                "NUM_TILES_N": num_tiles_n,
            },
            tilecnt=tilecnt,
        )

    def estimate_resources(self, problem, inner_block):
        bm = int(inner_block["BLOCK_SIZE_M"])
        bn = int(inner_block["BLOCK_SIZE_N"])
        bk = int(inner_block["BLOCK_SIZE_K"])
        # Resident K blocks only: packed/unpacked weights, NZ transforms,
        # scale pairs and their 64-bit offsets/masks, with Vector headroom.
        ub_bytes = bn * bk * (1 + 4 * 2 + 8 + 1)
        ub_bytes += (bm + bn) * (bk // 32) * (1 + 1 + 8 + 1)
        return ResourceEstimate(
            engine=self.engine,
            l1_bytes=2 * (bm * bk + bn * bk + (bm + bn) * (bk // 32)),
            l0a_bytes=2 * bm * bk,
            l0b_bytes=2 * bn * bk,
            l0c_bytes=4 * bm * bn,
            ub_bytes=ub_bytes + 16 * 1024,
            aic_parallelism_limit=(
                problem.hardware.aic_count if problem.hardware else None),
        )

    def estimate_work(self, problem, selection, runtime):
        batch, m, n, k, *_ = self._shape(problem)
        tile_m = int(selection.tile_geometry["TILE_M"])
        tile_n = int(selection.tile_geometry["TILE_N"])
        bm = int(selection.inner_block["BLOCK_SIZE_M"])
        bk = int(selection.inner_block["BLOCK_SIZE_K"])
        # Cube multiplies a padded MNK block; Vector prepares weights once
        # per M block, reusing them across its BM rows.
        logical = batch * m * n * k + batch * cdiv(m, bm) * n * k
        padded_k = cdiv(k, bk) * bk
        tile_volume = (tile_m + tile_m // bm) * tile_n * padded_k
        executed = int(runtime.tilecnt) * tile_volume
        return WorkEstimate(logical, executed, tile_volume, executed - logical)

    def tile_footprint(self, resolved, tile_id, tensor, *, role, index):
        args = resolved.runtime.args
        tile_m, tile_n = int(args["TILE_M"]), int(args["TILE_N"])
        num_m, num_n = int(args["NUM_TILES_M"]), int(args["NUM_TILES_N"])
        batch, local = divmod(int(tile_id), num_m * num_n)
        mi, ni = divmod(local, num_n)
        m0, n0 = mi * tile_m, ni * tile_n
        rows = min(tile_m, int(args["M"]) - m0)
        cols = min(tile_n, int(args["N"]) - n0)
        if role == "output":
            return TileFootprint((batch, m0, n0), (1, rows, cols))
        if index == 0:
            return TileFootprint((batch, m0, 0), (1, rows, int(args["K"])))
        if index == 2:
            return TileFootprint((batch, m0, 0), (1, rows, int(args["SCALE_K"])))
        if index == 3:
            return TileFootprint((batch, n0, 0), (1, cols, int(args["SCALE_K"])))
        # The packed weight input can have arbitrary contiguous storage shape.
        return TileFootprint.whole(tensor)


BATCHMATMUL = BatchMatmulSpec()

TILING_SPECS = (BATCHMATMUL,)
