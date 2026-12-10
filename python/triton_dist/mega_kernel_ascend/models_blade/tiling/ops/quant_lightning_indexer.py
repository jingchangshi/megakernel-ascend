# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Tiling plugin for Quant Lightning Indexer."""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType

import torch
from ...memory import tensors_overlap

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
    inner_block_fields=frozenset({"BLOCK_S2", "BLOCK_D", "BLOCK_G", "BLOCK_TOPK", "BLOCK_TOPK_KEEP"}),
    tile_geometry_fields=frozenset({"TILE_ROWS"}),
)


def query_block_rows(query):
    return 2 if int(query.shape[0]) * int(query.shape[1]) <= 64 else 4


def _attrs(problem):
    return problem.semantic_attrs or {}


@dataclass(frozen=True)
class QuantLightningIndexerSpec(FixedInnerBlockSpec):
    key = "quant_lightning_indexer.rows"
    policy_version = "v1"
    contract = QLI_ROWS_V1
    # Like grouped_matmul_w4a8, MIX dispatch is budgeted per Cube core.
    engine = "aic"
    buffer_depths = MappingProxyType({"l1": 2, "l0a": 2, "l0b": 2, "l0c": 1, "ub": 1})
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
        # Logical candidate-capacity metadata stays independent of the
        # 32-lane vectors used by the streaming selection consumer.
        keep = max(256, 1 << (sparse_count - 1).bit_length())
        return {
            "BLOCK_S2": block_s2, "BLOCK_D": 128,
            "BLOCK_G": block_g,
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
        qk_bytes = int(problem.inputs[0].element_size())
        block_g = int(inner_block["BLOCK_G"])
        # Cube computes [S2,D] @ [D,G]. Each AIV receives half the key rows.
        a_bytes = block_s2 * block_d * qk_bytes
        b_bytes = block_g * block_d * qk_bytes
        # One head's QK, conversion/rounding, weighted contribution and
        # accumulator are live; there is no [S2/2,G] gather allocation.
        score_block = (block_s2 // 2) * 32 + block_s2 * 40
        # Full score loads, local FP32 lane IDs, masks and reduction operands.
        # Previous/best score and absolute index are scalar loop state.
        selection_state = 32 * (8 + 6 * 4 + 4)
        resident = max(score_block, selection_state) + 32 * 1024
        # Regbase MIX/SIMT reserves cache space: the default usable UB budget
        # is 216 KiB, even if the supplied hardware profile reports more UB.
        profile_ub = problem.hardware.ub_bytes if problem.hardware else None
        reserved = max(0, int(profile_ub) - 216 * 1024) if profile_ub is not None else 0
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=resident + reserved,
            l1_bytes=(a_bytes + b_bytes) * self.buffer_depths["l1"],
            l0a_bytes=a_bytes * self.buffer_depths["l0a"],
            l0b_bytes=b_bytes * self.buffer_depths["l0b"],
            l0c_bytes=block_s2 * block_g * 4 * self.buffer_depths["l0c"],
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
        # Query/weights/query-scale, output and workspace share the flattened
        # (B,S1) row split. Never identify K as a row tensor just because S2=S1.
        b = int(resolved.runtime.args["B"])
        s1 = int(resolved.runtime.args["S1"])
        tile_rows = int(resolved.runtime.args["TILE_ROWS"])
        is_row_tensor = role == "output" or (role == "input" and index in (0, 2, 3))
        if is_row_tensor and len(shape) >= 2 and shape[:2] == (b, s1):
            batch, tile = divmod(int(tile_id), cdiv(s1, tile_rows))
            start = tile * tile_rows
            if batch >= b:
                return None
            return TileFootprint(
                (batch, start) + (0,) * (len(shape) - 2),
                (1, min(tile_rows, s1 - start)) + shape[2:],
            )
        return TileFootprint.whole(tensor)


QUANT_LIGHTNING_INDEXER = QuantLightningIndexerSpec()
TILING_SPECS = (QUANT_LIGHTNING_INDEXER,)
