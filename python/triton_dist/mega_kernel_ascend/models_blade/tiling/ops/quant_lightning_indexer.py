# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for Quant Lightning Indexer."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

import torch
from ...target.tensor_utils import tensors_overlap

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
from ._selection import fixed_inner_candidates, fixed_selection


QLI_ROWS_V1 = TilingContract(
    packed_layout=PackedLayout(fields=(
        "B", "S1", "G", "D", "S2", "SPARSE_COUNT", "SPARSE_MODE",
        "KEY_LAYOUT", "BLOCK_SIZE", "MAX_BLOCKS", "TILE_ROWS",
    )),
    inner_block_fields=frozenset({"BLOCK_S2", "BLOCK_D", "BLOCK_G", "BLOCK_TOPK", "BLOCK_TOPK_KEEP", "LOCAL_CAP"}),
    tile_geometry_fields=frozenset({"TILE_ROWS"}),
)


def query_block_rows(query):
    return 2 if int(query.shape[0]) * int(query.shape[1]) <= 64 else 4


def key_window_tiles(query, block_s2):
    # One K panel per MMAD and one L0C accumulator per panel.
    return 2 if int(query.shape[0]) * int(query.shape[1]) <= 256 and block_s2 == 128 else 1


_UB_LIMIT = 216 * 1024  # Regbase MIX reserves the rest for cache.


def _ub_budget(problem):
    size = problem.hardware.ub_bytes if problem.hardware else None
    return min(int(size), _UB_LIMIT) if size else _UB_LIMIT


def _resident_bytes(rows, group, width, keep, capacity):
    # Per AIV: two FIX slots, factors, FP8 keys and output indices. Reserve
    # scratch for histogram reductions, scale/score vectors and alignment.
    qk = 2 * rows * group * max(width, 64) * 4
    factors = rows * group * 4
    # Histogram storage doubles as aligned GT/EQ staging. The fused first
    # byte is already live during scoring for one row per vector core.
    scoring = qk + factors + (4 * capacity if rows == 1 else 0)
    # Keep the previous 16-bit position allowance as headroom so fusing
    # index expansion does not change which shapes use local selection.
    selection = capacity * 4 + keep * (4 + 2) + 256 * 4
    return rows * capacity * 2 + max(scoring, selection) + 32 * 1024


def _attrs(problem):
    return problem.semantic_attrs or {}


@dataclass(frozen=True)
class QuantLightningIndexerSpec(FixedInnerBlockSpec):
    key = "quant_lightning_indexer.rows"
    policy_version = "v1"
    contract = QLI_ROWS_V1
    # Like grouped_matmul_w4a8, MIX dispatch is budgeted per Cube core.
    engine = "aic"
    buffer_depths = MappingProxyType({"l1": 3, "l0a": 2, "l0b": 2, "l0c": 1, "ub": 1})
    default_configs = ()

    @staticmethod
    def _query_shape(query):
        if query.ndim != 4:
            raise ValueError("query must be a rank-4 tensor")
        b, s1, g, d = (int(x) for x in query.shape)
        if b <= 0 or s1 <= 0:
            raise ValueError("quant_lightning_indexer requires positive B and S1")
        if d != 128:
            raise ValueError("quant_lightning_indexer requires head_dim == 128")
        if g not in (8, 16, 24, 32, 64):
            raise ValueError("query head count must be one of {8, 16, 24, 32, 64}")
        return b, s1, g, d

    @staticmethod
    def qk_workspace_shape(query):
        return (*query.shape[:2], 1)

    @staticmethod
    def indices_workspace_shape(query, capacity, sparse_count):
        # INT8 TopK rereads FP32 scores from GM. FP8 selects from encoded keys.
        width = capacity if query.dtype == torch.int8 and capacity >= sparse_count else 1
        return (*query.shape[:2], width)

    @staticmethod
    def score_workspace_shape(workspace, capacity=None):
        b, s1, width = workspace.shape
        s2 = width if capacity is None else capacity
        width = cdiv(int(s2), 32) * 16 if s2 > 4096 else 1
        return b, s1, width

    def _inner_block(self, problem):
        # Compile a bounded candidate capacity; SPARSE_COUNT itself stays in
        # the runtime ABI and controls only how many winners are written.
        sparse_count = int(_attrs(problem).get("sparse_count", 2048))
        if not 1 <= sparse_count <= 2048:
            raise ValueError("sparse_count must be in [1, 2048]")
        _, _, _, _, s2, layout, page_size, _ = self._shape(problem)
        block_s2 = 128 if s2 >= 128 else 32
        if layout == 2:
            block_s2 = min(block_s2, page_size & -page_size)
        block_g = max(16, 1 << (int(problem.inputs[0].shape[2]) - 1).bit_length())
        keep = max(256, 1 << (sparse_count - 1).bit_length())
        query = problem.inputs[0]
        rows = query_block_rows(query) // 2
        # Size from the allocated KV range, never the current replay length.
        # Beyond one
        # merge chunk retain streaming and its history/tie ordering.
        capacity = cdiv(s2, 256) * 256
        if query.dtype == torch.int8 or capacity > 16384:
            capacity = 0
        elif _resident_bytes(rows, block_g, block_s2, keep, capacity) > _ub_budget(problem):
            # Small FP8 rows may have only a placeholder GM score buffer.
            if 2 * int(problem.outputs[3].shape[-1]) < s2:
                raise ValueError("QLI needs either more UB or a full encoded score workspace")
            capacity = 0
        return {
            "BLOCK_S2": block_s2, "BLOCK_D": 128,
            "BLOCK_G": block_g, "LOCAL_CAP": capacity,
            # Runtime traversal window; no full-trunk UB allocation is needed.
            "BLOCK_TOPK": max(keep, min(16384, 1 << (max(s2, 256) - 1).bit_length())), "BLOCK_TOPK_KEEP": keep,
        }

    def baseline(self, problem, request):
        return fixed_selection(
            request, self.contract, self._inner_block(problem),
            self._default_geometry(problem))

    def generate_inner_blocks(self, problem, request):
        return fixed_inner_candidates(
            request, self.contract, self._inner_block(problem))

    def _shape(self, problem):
        if len(problem.inputs) != 8 or len(problem.outputs) != 4:
            raise ValueError(
                "quant_lightning_indexer expects eight inputs and "
                "[sparse_indices, workspace, qk_workspace, score_workspace] outputs")
        (query, key, weights, query_dequant_scale, key_dequant_scale,
         actual_seq_lengths_query, actual_seq_lengths_key, block_table) = problem.inputs
        sparse_indices, workspace, qk_workspace, score_workspace = problem.outputs
        attrs = _attrs(problem)
        key_layout = attrs.get("key_layout", "BSND")
        sparse_count = attrs.get("sparse_count", 2048)
        sparse_mode = attrs.get("sparse_mode", 3)
        key_layout = str(key_layout).upper()
        if key_layout not in ("BSND", "PA_BSND"):
            raise ValueError("key_layout must be BSND or PA_BSND")
        if query.ndim != 4 or key.ndim != 4:
            raise ValueError("query and key must be rank-4 tensors")
        b, s1, g, d = self._query_shape(query)
        if int(key.shape[2]) != 1 or int(key.shape[3]) != d:
            raise ValueError("key must have K_N == 1 and the same head_dim as query")
        if query.dtype != key.dtype:
            raise TypeError("query and key dtypes must match")
        qk_name = str(query.dtype).lower()
        is_fp8 = qk_name == "torch.float8_e4m3fn"
        if query.dtype == torch.int8:
            expected_weight = torch.float16
            expected_scale = torch.float16
        elif is_fp8:
            valid_pair = (
                (weights.dtype == torch.float16 and
                 query_dequant_scale.dtype == torch.float16) or
                (weights.dtype == torch.bfloat16 and
                 query_dequant_scale.dtype == torch.float32)
            )
            if not valid_pair:
                raise TypeError(
                    "FP8 requires FP16 weights/scales or BF16 weights with FP32 scales")
            expected_weight = weights.dtype
            expected_scale = query_dequant_scale.dtype
        else:
            raise TypeError("query/key must be INT8 or FP8 E4M3FN")
        if weights.dtype != expected_weight:
            raise TypeError(f"weights must have dtype {expected_weight}")
        if (query_dequant_scale.dtype != expected_scale or
                key_dequant_scale.dtype != expected_scale):
            raise TypeError(f"dequant scales must have dtype {expected_scale}")
        if weights.shape != query_dequant_scale.shape or tuple(weights.shape) != (b, s1, g):
            raise ValueError("weights and query_dequant_scale must be [B,S1,G]")
        if tuple(actual_seq_lengths_query.shape) != (b,) or tuple(actual_seq_lengths_key.shape) != (b,):
            raise ValueError("actual sequence length tensors must have shape [B]")
        if (actual_seq_lengths_query.dtype != torch.int32 or
                actual_seq_lengths_key.dtype != torch.int32):
            raise TypeError("actual sequence length tensors must be INT32")
        if block_table.dtype != torch.int32 or block_table.ndim != 2 or int(block_table.shape[0]) != b:
            raise ValueError("block_table must be INT32 with shape [B,max_blocks]")
        if key_layout == "PA_BSND":
            block_size = int(key.shape[1])
            if block_size <= 0 or block_size > 1024 or block_size % 16:
                raise ValueError("PA block_size must be a multiple of 16 in (0,1024]")
            if int(key.shape[0]) <= 0 or int(block_table.shape[1]) <= 0:
                raise ValueError("PA key block count and max_blocks must be positive")
            s2 = int(block_table.shape[1]) * block_size
            expected_key_scale = tuple(key.shape[:3])
        else:
            if int(key.shape[0]) != b:
                raise ValueError("BSND query/key batch sizes must match")
            s2 = int(key.shape[1])
            expected_key_scale = (b, s2, 1)
        if tuple(key_dequant_scale.shape) != expected_key_scale:
            raise ValueError(
                f"key_dequant_scale must have shape {expected_key_scale}")
        sparse_count = int(sparse_count)
        sparse_mode = int(sparse_mode)
        if not 1 <= sparse_count <= 2048:
            raise ValueError("sparse_count must be in [1, 2048]")
        if sparse_mode not in (0, 3):
            raise ValueError("sparse_mode must be 0 or 3")
        if tuple(sparse_indices.shape) != (b, s1, 1, sparse_count):
            raise ValueError("sparse_indices must be [B,S1,1,sparse_count]")
        if sparse_indices.dtype != torch.int32:
            raise TypeError("sparse_indices must be INT32")
        shape = (b, s1, s2)
        if attrs.get("indices_only", False):
            shape = self.indices_workspace_shape(query, s2, sparse_count)
        if tuple(workspace.shape) != shape or workspace.dtype != torch.float32:
            raise ValueError(f"workspace must be FP32 with shape {shape}")
        qk_shape = self.qk_workspace_shape(query)
        qk_dtype = torch.int32 if query.dtype == torch.int8 else torch.float32
        legacy_qk = (b, s1, 32, max(16, 1 << (g - 1).bit_length()))
        if tuple(qk_workspace.shape) not in (qk_shape, legacy_qk) or qk_workspace.dtype != qk_dtype:
            raise ValueError(f"qk_workspace must be {qk_dtype} with shape {qk_shape} or {legacy_qk}")
        score_shape = self.score_workspace_shape(workspace, s2)
        legacy_score = (b, s1, cdiv(s2, 32) * 32)
        if tuple(score_workspace.shape) not in (score_shape, legacy_score) or score_workspace.dtype != torch.float32:
            raise ValueError(f"score_workspace must be FP32 with shape {score_shape} or {legacy_score}")
        tensors = (
            query, key, weights, query_dequant_scale, key_dequant_scale,
            actual_seq_lengths_query, actual_seq_lengths_key, block_table,
            sparse_indices, workspace, qk_workspace, score_workspace,
        )
        if not all(tensor.is_contiguous() for tensor in tensors):
            raise ValueError("quant_lightning_indexer requires contiguous tensors")
        devices = {tensor.device for tensor in tensors}
        if len(devices) != 1:
            raise ValueError("all quant_lightning_indexer tensors must share one device")
        names = (
            "query", "key", "weights", "query_dequant_scale", "key_dequant_scale",
            "actual_seq_lengths_query", "actual_seq_lengths_key", "block_table",
            "sparse_indices", "workspace", "qk_workspace", "score_workspace",
        )
        # Like grouped_matmul_w4a8, reject overlapping byte ranges before
        # registration. Check every output against inputs and earlier outputs,
        # including identical tensor objects supplied through generic make_op.
        for i in range(len(problem.inputs), len(tensors)):
            output = tensors[i]
            if output.numel() == 0:
                continue
            for name, tensor in zip(names[:i], tensors[:i]):
                if tensor.numel() == 0:
                    continue
                if tensors_overlap(output, tensor):
                    raise ValueError(f"QLI {names[i]} must not overlap {name}")
        layout_code = 2 if key_layout == "PA_BSND" else 0
        block_size = int(key.shape[1]) if layout_code == 2 else 0
        max_blocks = int(block_table.shape[1]) if layout_code == 2 else 0
        return b, s1, g, d, s2, layout_code, block_size, max_blocks

    def _default_geometry(self, problem):
        return {"TILE_ROWS": query_block_rows(problem.inputs[0])}

    def _geometry_candidates(self, problem, inner_block):
        del inner_block
        # Match the AscendC S1 window in analytical selection as well as baseline.
        return (self._default_geometry(problem),)

    def resolve(self, problem, selection):
        b, s1, g, d, s2, layout, block_size, max_blocks = self._shape(problem)
        attrs = _attrs(problem)
        sparse_count = int(attrs.get("sparse_count", 2048))
        sparse_mode = int(attrs.get("sparse_mode", 3))
        if dict(selection.inner_block) != self._inner_block(problem):
            raise ValueError("QLI InnerBlock does not match the candidate capacity")
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        if tile_rows <= 0:
            raise ValueError("TILE_ROWS must be positive")
        return RuntimeTiling(
            args={
                "B": b, "S1": s1, "G": g, "D": d, "S2": s2,
                "SPARSE_COUNT": sparse_count, "SPARSE_MODE": sparse_mode,
                "KEY_LAYOUT": layout, "BLOCK_SIZE": block_size,
                "MAX_BLOCKS": max_blocks, "TILE_ROWS": tile_rows,
            },
            tilecnt=b * cdiv(s1, tile_rows),
        )

    def estimate_resources(self, problem, inner_block):
        block_s2 = int(inner_block["BLOCK_S2"])
        block_d = int(inner_block["BLOCK_D"])
        query = problem.inputs[0]
        qk_bytes = int(query.element_size())
        block_g = int(inner_block["BLOCK_G"])
        query_rows = query_block_rows(query)
        rows = query_rows // 2
        # Q stays in L1 while each of the three K banks holds a window.
        k_tiles = key_window_tiles(query, block_s2)
        m = query_rows * block_g
        pitch = max(64, block_s2)
        a_bytes = m * block_d * qk_bytes
        b_bytes = pitch * block_d * qk_bytes
        product_bytes = k_tiles * m * pitch * 4
        keep = int(inner_block["BLOCK_TOPK_KEEP"])
        capacity = int(inner_block["LOCAL_CAP"])
        resident = _resident_bytes(rows, block_g, block_s2, keep, capacity)
        overlap = k_tiles == 2 and rows == 1 and capacity > 0 and 3 * product_bytes <= 256 * 1024
        if overlap:
            # One extra 128-column panel in each QK slot during scoring.
            resident += 2 * rows * block_g * pitch * 4
        if not capacity:
            # Streaming selection follows scoring. The two stages can reuse UB.
            compact = problem.inputs[0].dtype != torch.int8
            chunk = 16384 if compact else 6144
            cap = int(inner_block["BLOCK_TOPK"])
            extent = min(chunk, cap) + keep
            merge = 3 * extent * (2 if compact else 4) + 4 * keep * 4 + 256 * 4
            resident = max(resident, merge + 32 * 1024)
        profile_ub = problem.hardware.ub_bytes if problem.hardware else None
        reserved = max(0, int(profile_ub) - _UB_LIMIT) if profile_ub else 0
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=resident + reserved,
            l1_bytes=a_bytes + self.buffer_depths["l1"] * k_tiles * b_bytes,
            l0a_bytes=a_bytes * self.buffer_depths["l0a"],
            l0b_bytes=b_bytes * self.buffer_depths["l0b"] * (k_tiles if overlap else 1),
            l0c_bytes=product_bytes * (3 if overlap else 1),
            aic_parallelism_limit=(
                problem.hardware.aic_count if problem.hardware else None),
        )

    def estimate_work(self, problem, selection, runtime):
        del runtime
        b, s1, g, d, s2, layout, block_size, max_blocks = self._shape(problem)
        tile_rows = int(selection.tile_geometry["TILE_ROWS"])
        block_s2 = int(selection.inner_block["BLOCK_S2"])
        # Length tensors are device data: model the full visible length.
        sparse_count = int(_attrs(problem).get("sparse_count", 2048))
        rows = b * s1
        chunks = (max_blocks * cdiv(block_size, block_s2)
                  if layout == 2 else cdiv(s2, block_s2))
        block_g = int(selection.inner_block["BLOCK_G"])
        # Dot executes padded heads; GM scratch is written/read once per
        # chunk; Vector accumulates only the real heads.
        score_work = chunks * block_s2 * (block_g * d + 2 * block_g + g)
        padded_s2 = cdiv(s2, 32) * 32
        ranks = min(sparse_count, s2)
        # Prepare padded scores once, then scan the full row for each rank.
        topk_work = padded_s2 + ranks * padded_s2 * 12 + sparse_count
        logical_topk = ranks * s2 * 12 + sparse_count
        logical = rows * (s2 * g * (d + 1) + logical_topk)
        executed = rows * (score_work + topk_work)
        return WorkEstimate(logical, executed,
                            tile_rows * (score_work + topk_work),
                            executed - logical)

    def tile_footprint(self, resolved, tile_id, tensor, *, role, index):
        shape = tuple(int(x) for x in tensor.shape)
        if shape == ():
            return TileFootprint.whole(tensor)
        b = int(resolved.runtime.args["B"])
        s1 = int(resolved.runtime.args["S1"])
        tile_rows = int(resolved.runtime.args["TILE_ROWS"])
        batch, tile = divmod(int(tile_id), cdiv(s1, tile_rows))
        if not 0 <= batch < b:
            return None
        # Match AscendC's publication boundary for sparse indices. Consumers
        # must see all query windows in the batch before using the index table.
        if role == "output":
            if index == 0 and len(shape) == 4:
                return TileFootprint((batch, 0, 0, 0), (1,) + shape[1:])
            return TileFootprint.whole(tensor)
        if role == "input" and index in (0, 2, 3) and shape[:2] == (b, s1):
            start = tile * tile_rows
            return TileFootprint(
                (batch, start) + (0,) * (len(shape) - 2),
                (1, min(tile_rows, s1 - start)) + shape[2:],
            )
        # Paged K and scales can refer to any physical page across batches.
        if role == "input" and shape[0] == b:
            dense_k = index in (1, 4) and int(resolved.runtime.args["KEY_LAYOUT"]) == 0
            if dense_k or index in (5, 6, 7):
                return TileFootprint((batch,) + (0,) * (len(shape) - 1), (1,) + shape[1:])
        return TileFootprint.whole(tensor)


QUANT_LIGHTNING_INDEXER = QuantLightningIndexerSpec()
TILING_SPECS = (QUANT_LIGHTNING_INDEXER,)
