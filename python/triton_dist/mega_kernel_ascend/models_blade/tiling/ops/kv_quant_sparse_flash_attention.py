# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Structured tiling for correctness-first KV-quant sparse attention."""

from dataclasses import dataclass
from types import MappingProxyType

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
from ._selection import fixed_inner_candidates, fixed_selection, merge_geometry


@dataclass(frozen=True)
class KvSparsePrepareSpec(FixedInnerBlockSpec):
    key = "kv_quant_sparse_flash_attention.prepare"
    policy_version = "cube_v1"
    contract = TilingContract(
        packed_layout=PackedLayout(
            fields=(
                "B",
                "S1",
                "KV_CAPACITY",
                "SPARSE_COUNT",
                "TILE_RECORDS",
                "RECORD_BLOCKS",
            )
        ),
        inner_block_fields=frozenset({"BLOCK_D", "BLOCK_ROPE"}),
        tile_geometry_fields=frozenset({"TILE_RECORDS"}),
    )
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 1})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_D": 512, "BLOCK_ROPE": 64})

    def _default_geometry(self, problem):
        sparse_count = int(problem.inputs[1].shape[-1])
        return {"TILE_RECORDS": 64 if sparse_count >= 2048 else 8}

    def _geometry_candidates(self, problem, inner_block):
        del inner_block
        return (self._default_geometry(problem),)

    def resolve(self, problem, selection):
        tile_records = int(selection.tile_geometry["TILE_RECORDS"])
        if tile_records <= 0:
            raise ValueError("kv sparse prepare requires positive TILE_RECORDS")
        key, sparse = problem.inputs
        b, kv_capacity = int(key.shape[0]), int(key.shape[1])
        s1, sparse_count = int(sparse.shape[1]), int(sparse.shape[-1])
        record_blocks = cdiv(sparse_count, tile_records)
        return RuntimeTiling(
            args={
                "B": b,
                "S1": s1,
                "KV_CAPACITY": kv_capacity,
                "SPARSE_COUNT": sparse_count,
                "TILE_RECORDS": tile_records,
                "RECORD_BLOCKS": record_blocks,
            },
            tilecnt=b * s1 * record_blocks,
        )

    def estimate_resources(self, problem, inner_block):
        del problem
        block_d = int(inner_block["BLOCK_D"])
        block_rope = int(inner_block["BLOCK_ROPE"])
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=block_d * 10 + block_rope * 4 + 4096,
        )

    def estimate_work(self, problem, selection, runtime):
        del problem, selection
        work = (
            int(runtime.args["B"])
            * int(runtime.args["S1"])
            * int(runtime.args["SPARSE_COUNT"])
            * 576
        )
        return WorkEstimate(work, work, 576, 0)

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        sparse_count = int(resolved.runtime.args["SPARSE_COUNT"])
        q_seq = int(resolved.runtime.args["S1"])
        tile_records = int(resolved.tile_geometry["TILE_RECORDS"])
        record_blocks = cdiv(sparse_count, tile_records)
        sparse_idx = (int(tile_id) % record_blocks) * tile_records
        record_count = min(tile_records, sparse_count - sparse_idx)
        query_linear = int(tile_id) // record_blocks
        batch_idx, query_idx = divmod(query_linear, q_seq)
        shape = tuple(int(v) for v in tensor.shape)
        if role == "output" and len(shape) == 4:
            return TileFootprint(
                (batch_idx, query_idx, sparse_idx, 0),
                (1, 1, record_count, shape[-1]),
            )
        if role == "input" and index == 1 and len(shape) == 4:
            return TileFootprint(
                (batch_idx, query_idx, 0, sparse_idx),
                (1, 1, 1, record_count),
            )
        # Runtime sparse indices select packed-KV; this input is external.
        return TileFootprint.whole(tensor)


@dataclass(frozen=True)
class KvSparseQkCubeSpec(FixedInnerBlockSpec):
    key = "kv_quant_sparse_flash_attention.qk_cube"
    policy_version = "cube_v1"
    contract = TilingContract(
        packed_layout=PackedLayout(
            fields=(
                "B", "S1", "N1", "SPARSE_COUNT",
                "HEAD_BLOCKS", "SPARSE_BLOCKS", "TILE_SPARSE",
            )
        ),
        inner_block_fields=frozenset({"BLOCK_M", "BLOCK_N", "BLOCK_K"}),
        tile_geometry_fields=frozenset({"TILE_HEADS", "TILE_SPARSE"}),
    )
    engine = "aic"
    buffer_depths = MappingProxyType({"l1": 2, "l0a": 2, "l0b": 2, "l0c": 1})
    default_configs = ()
    fixed_inner_block = MappingProxyType(
        {"BLOCK_M": 16, "BLOCK_N": 16, "BLOCK_K": 16}
    )

    def _default_geometry(self, problem):
        sparse_count = int(problem.inputs[1].shape[2])
        return {
            "TILE_HEADS": 16,
            "TILE_SPARSE": 64 if sparse_count >= 2048 else 16,
        }

    def _geometry_candidates(self, problem, inner_block):
        del inner_block
        return (self._default_geometry(problem),)

    def resolve(self, problem, selection):
        query, selected_k = problem.inputs
        b, s1, n1 = (int(v) for v in query.shape[:3])
        sparse_count = int(selected_k.shape[2])
        bm = int(selection.inner_block["BLOCK_M"])
        bn = int(selection.inner_block["BLOCK_N"])
        tile_heads = int(selection.tile_geometry["TILE_HEADS"])
        tile_sparse = int(selection.tile_geometry["TILE_SPARSE"])
        if tile_heads != bm:
            raise ValueError("QK head tile must match its compiled Cube M block")
        if tile_sparse < bn or tile_sparse % bn:
            raise ValueError("QK sparse tile must be a positive multiple of its Cube N block")
        head_blocks, sparse_blocks = cdiv(n1, tile_heads), cdiv(sparse_count, tile_sparse)
        return RuntimeTiling(
            args={
                "B": b,
                "S1": s1,
                "N1": n1,
                "SPARSE_COUNT": sparse_count,
                "HEAD_BLOCKS": head_blocks,
                "SPARSE_BLOCKS": sparse_blocks,
                "TILE_SPARSE": tile_sparse,
            },
            tilecnt=b * s1 * head_blocks * sparse_blocks,
        )

    def estimate_resources(self, problem, inner_block):
        bm, bn, bk = (int(inner_block[n]) for n in ("BLOCK_M", "BLOCK_N", "BLOCK_K"))
        return ResourceEstimate(
            engine=self.engine,
            l1_bytes=(bm * bk + bn * bk) * 4,
            l0a_bytes=bm * bk * 4,
            l0b_bytes=bn * bk * 4,
            l0c_bytes=bm * bn * 4,
            aic_parallelism_limit=(problem.hardware.aic_count if problem.hardware else None),
        )

    def estimate_work(self, problem, selection, runtime):
        del selection
        query, selected_k = problem.inputs
        logical = int(query.shape[0] * query.shape[1] * query.shape[2] * selected_k.shape[2] * 576)
        return WorkEstimate(logical, logical, logical // max(runtime.tilecnt, 1), 0)

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        args = resolved.runtime.args
        head_blocks = int(args["HEAD_BLOCKS"])
        sparse_blocks = int(args["SPARSE_BLOCKS"])
        tile_heads = int(resolved.tile_geometry["TILE_HEADS"])
        tile_sparse = int(resolved.tile_geometry["TILE_SPARSE"])
        sparse_block = int(tile_id) % sparse_blocks
        head_block = (int(tile_id) // sparse_blocks) % head_blocks
        query_linear = int(tile_id) // (sparse_blocks * head_blocks)
        batch_idx, query_idx = divmod(query_linear, int(args["S1"]))
        head_start = head_block * tile_heads
        sparse_start = sparse_block * tile_sparse
        shape = tuple(int(v) for v in tensor.shape)
        if len(shape) != 4:
            return TileFootprint.whole(tensor)
        if role == "output":
            return TileFootprint(
                (batch_idx, query_idx, head_start, sparse_start),
                (1, 1, tile_heads, tile_sparse),
            )
        if index == 0:
            return TileFootprint(
                (batch_idx, query_idx, head_start, 0),
                (1, 1, tile_heads, shape[-1]),
            )
        return TileFootprint(
            (batch_idx, query_idx, sparse_start, 0),
            (1, 1, tile_sparse, shape[-1]),
        )


@dataclass(frozen=True)
class KvSparseSoftmaxSpec(FixedInnerBlockSpec):
    key = "kv_quant_sparse_flash_attention.softmax"
    policy_version = "cube_v1"
    contract = TilingContract(
        packed_layout=PackedLayout(
            fields=("B", "S1", "N1", "SPARSE_COUNT", "SPARSE_MODE")
        ),
        inner_block_fields=frozenset({"BLOCK_S"}),
        tile_geometry_fields=frozenset({"TILE_ROWS"}),
    )
    engine = "aiv"
    buffer_depths = MappingProxyType({"ub": 1})
    default_configs = ()
    fixed_inner_block = MappingProxyType({"BLOCK_S": 128})

    def _default_geometry(self, problem):
        del problem
        return {"TILE_ROWS": 1}

    def _geometry_candidates(self, problem, inner_block):
        del problem, inner_block
        return ({"TILE_ROWS": 1},)

    def resolve(self, problem, selection):
        if int(selection.tile_geometry["TILE_ROWS"]) != 1:
            raise ValueError("kv sparse softmax requires TILE_ROWS=1")
        scores = problem.inputs[0]
        b, s1, n1, sparse_count = (int(v) for v in scores.shape)
        sparse_mode = int(problem.semantic_attrs["sparse_mode"])
        return RuntimeTiling(
            args={
                "B": b,
                "S1": s1,
                "N1": n1,
                "SPARSE_COUNT": sparse_count,
                "SPARSE_MODE": sparse_mode,
            },
            tilecnt=b * s1 * n1,
        )

    def estimate_resources(self, problem, inner_block):
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=int(inner_block["BLOCK_S"]) * 12 + 4096,
            aiv_parallelism_limit=(problem.hardware.aiv_count if problem.hardware else None),
        )

    def estimate_work(self, problem, selection, runtime):
        del problem, selection
        logical = runtime.tilecnt * int(runtime.args["SPARSE_COUNT"]) * 3
        return WorkEstimate(logical, logical, logical // max(runtime.tilecnt, 1), 0)

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        args = resolved.runtime.args
        heads = int(args["N1"])
        q_seq = int(args["S1"])
        query_linear, head_idx = divmod(int(tile_id), heads)
        batch_idx, query_idx = divmod(query_linear, q_seq)
        if role == "input" and index == 1:
            return TileFootprint((batch_idx,), (1,))
        return TileFootprint(
            (batch_idx, query_idx, head_idx, 0),
            (1, 1, 1, int(args["SPARSE_COUNT"])),
        )


@dataclass(frozen=True)
class KvSparsePvCubeSpec(FixedInnerBlockSpec):
    key = "kv_quant_sparse_flash_attention.pv_cube"
    policy_version = "cube_v1"
    contract = TilingContract(
        packed_layout=PackedLayout(
            fields=(
                "B", "S1", "N1", "SPARSE_COUNT",
                "HEAD_BLOCKS", "OUTPUT_BLOCKS",
            )
        ),
        inner_block_fields=frozenset({"BLOCK_M", "BLOCK_N", "BLOCK_K"}),
        tile_geometry_fields=frozenset({"TILE_HEADS", "TILE_OUTPUT"}),
    )
    engine = "aic"
    buffer_depths = MappingProxyType({"l1": 2, "l0a": 2, "l0b": 2, "l0c": 1})
    default_configs = ()
    fixed_inner_block = MappingProxyType(
        {"BLOCK_M": 16, "BLOCK_N": 128, "BLOCK_K": 16}
    )

    def _default_geometry(self, problem):
        del problem
        return {"TILE_HEADS": 16, "TILE_OUTPUT": 128}

    def _geometry_candidates(self, problem, inner_block):
        del problem, inner_block
        return ({"TILE_HEADS": 16, "TILE_OUTPUT": 128},)

    def resolve(self, problem, selection):
        probabilities, selected_v = problem.inputs
        b, s1, n1, sparse_count = (int(v) for v in probabilities.shape)
        bm = int(selection.inner_block["BLOCK_M"])
        bn = int(selection.inner_block["BLOCK_N"])
        tile_heads = int(selection.tile_geometry["TILE_HEADS"])
        tile_output = int(selection.tile_geometry["TILE_OUTPUT"])
        if tile_heads != bm or tile_output != bn:
            raise ValueError("PV tile geometry must match its compiled Cube block")
        head_blocks = cdiv(n1, tile_heads)
        output_blocks = cdiv(int(selected_v.shape[-1]), tile_output)
        return RuntimeTiling(
            args={
                "B": b,
                "S1": s1,
                "N1": n1,
                "SPARSE_COUNT": sparse_count,
                "HEAD_BLOCKS": head_blocks,
                "OUTPUT_BLOCKS": output_blocks,
            },
            tilecnt=b * s1 * head_blocks * output_blocks,
        )

    def estimate_resources(self, problem, inner_block):
        bm, bn, bk = (int(inner_block[n]) for n in ("BLOCK_M", "BLOCK_N", "BLOCK_K"))
        return ResourceEstimate(
            engine=self.engine,
            l1_bytes=(bm * bk + bn * bk) * 4,
            l0a_bytes=bm * bk * 4,
            l0b_bytes=bn * bk * 4,
            l0c_bytes=bm * bn * 4,
            aic_parallelism_limit=(problem.hardware.aic_count if problem.hardware else None),
        )

    def estimate_work(self, problem, selection, runtime):
        del selection
        probabilities, selected_v = problem.inputs
        logical = int(probabilities.numel() * selected_v.shape[-1])
        return WorkEstimate(logical, logical, logical // max(runtime.tilecnt, 1), 0)

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        args = resolved.runtime.args
        head_blocks = int(args["HEAD_BLOCKS"])
        output_blocks = int(args["OUTPUT_BLOCKS"])
        tile_heads = int(resolved.tile_geometry["TILE_HEADS"])
        tile_output = int(resolved.tile_geometry["TILE_OUTPUT"])
        output_block = int(tile_id) % output_blocks
        head_block = (int(tile_id) // output_blocks) % head_blocks
        query_linear = int(tile_id) // (output_blocks * head_blocks)
        batch_idx, query_idx = divmod(query_linear, int(args["S1"]))
        head_start = head_block * tile_heads
        output_start = output_block * tile_output
        shape = tuple(int(v) for v in tensor.shape)
        if len(shape) != 4:
            return TileFootprint.whole(tensor)
        if role == "output":
            return TileFootprint(
                (batch_idx, query_idx, head_start, output_start),
                (1, 1, tile_heads, tile_output),
            )
        if index == 0:
            return TileFootprint(
                (batch_idx, query_idx, head_start, 0),
                (1, 1, tile_heads, int(args["SPARSE_COUNT"])),
            )
        return TileFootprint(
            (batch_idx, query_idx, 0, output_start),
            (1, 1, shape[2], tile_output),
        )


KV_QUANT_SPARSE_PREPARE = KvSparsePrepareSpec()
KV_QUANT_SPARSE_QK_CUBE = KvSparseQkCubeSpec()
KV_QUANT_SPARSE_SOFTMAX = KvSparseSoftmaxSpec()
KV_QUANT_SPARSE_PV_CUBE = KvSparsePvCubeSpec()


@dataclass(frozen=True)
class KvQuantSparseFlashAttentionSpec:
    """Mixed Cube/two-Vector TLA online FlashAttention task per (token, head_group)."""

    key = "kv_quant_sparse_flash_attention.query"
    policy_version = "tla_online_flash_v1"
    contract = TilingContract(
        packed_layout=PackedLayout(fields=(
            "B", "S1", "KV_CAPACITY", "SPARSE_COUNT", "N1", "HEAD_GROUPS",
            "SPARSE_MODE", "BLOCK_SIZE", "MAX_BLOCKS", "BM",
        )),
        inner_block_fields=frozenset({"BM", "BN", "GR", "DOUBLE_BUF_SP", "Q_PARTIAL"}),
        tile_geometry_fields=frozenset({"TILE_SPARSE"}),
    )
    engine = "aic"
    buffer_depths = MappingProxyType({"ub": 1, "l1": 2, "l0a": 2, "l0b": 2, "l0c": 1})
    default_configs = ()

    @staticmethod
    def _inner_block_for(problem):
        n1 = int(problem.inputs[2].shape[2])
        if n1 <= 16:
            bm = 16
        elif n1 <= 32:
            bm = 32
        else:
            bm = 64
        return {
            "BM": bm,
            "BN": 128,
            "GR": 16,
            "DOUBLE_BUF_SP": 1,
            "Q_PARTIAL": 0,
        }

    def baseline(self, problem, request):
        return fixed_selection(
            request,
            self.contract,
            self._inner_block_for(problem),
            {"TILE_SPARSE": 128},
        )

    def generate_inner_blocks(self, problem, request):
        return fixed_inner_candidates(
            request,
            self.contract,
            self._inner_block_for(problem),
        )

    def generate_tile_geometries(self, problem, inner_block, request):
        del problem, inner_block
        return merge_geometry(request, self.contract, ({"TILE_SPARSE": 128},))

    def resolve(self, problem, selection):
        key, sparse, query, _, block_table = problem.inputs
        b, s1, n1 = (int(v) for v in query.shape[:3])
        sparse_count = int(sparse.shape[-1])
        layout_kv = str(problem.semantic_attrs.get("layout_kv", "BSND"))
        block_size = int(problem.semantic_attrs.get("block_size", 0))
        max_blocks = int(block_table.shape[1]) if layout_kv == "PA_BSND" else 1
        kv_capacity = max_blocks * block_size if layout_kv == "PA_BSND" else int(key.shape[1])
        bm = int(selection.inner_block["BM"])
        head_groups = cdiv(n1, bm)
        return RuntimeTiling(args={
            "B": b,
            "S1": s1,
            "KV_CAPACITY": kv_capacity,
            "SPARSE_COUNT": sparse_count,
            "N1": n1,
            "HEAD_GROUPS": head_groups,
            "SPARSE_MODE": int(problem.semantic_attrs["sparse_mode"]),
            "BLOCK_SIZE": block_size,
            "MAX_BLOCKS": max_blocks,
            "BM": bm,
        }, tilecnt=b * s1 * head_groups)

    def estimate_resources(self, problem, inner_block):
        del problem
        bm = int(inner_block["BM"])
        bn = int(inner_block["BN"])
        gr = int(inner_block["GR"])
        db = int(inner_block["DOUBLE_BUF_SP"])
        q_partial = int(inner_block["Q_PARTIAL"])
        vm = bm // 2
        p_slots = 2 if db else 1
        ub_bytes = (
            p_slots * vm * bn * 4
            + vm * 512 * 8
            + 8 * 512 * 2
            + 2 * (bn // 16) * (vm + 1) * 16 * 2
            + 2 * gr * 672 + 1536
            + 2 * 36 * (gr + 1) * 16 * 2
            + (8 * 640 * 2 if q_partial else 0)
            + 4 * bn * 4
            + 4096
        )
        kv_l1_k_blocks = 3 * 36 * (bn // 16)
        l1_bytes = (
            36 * (bm // 16)
            + kv_l1_k_blocks
        ) * 256 * 2
        l0c_bytes = (bn // 16 + 512 // 16) * (bm // 16) * 256 * 4
        return ResourceEstimate(
            engine=self.engine,
            ub_bytes=ub_bytes,
            l1_bytes=l1_bytes,
            l0a_bytes=16384,
            l0b_bytes=16384,
            l0c_bytes=l0c_bytes,
            aic_parallelism_limit=28,
            aiv_parallelism_limit=56,
        )

    def estimate_work(self, problem, selection, runtime):
        del problem, selection
        b, s1, heads, count, bm = (
            int(runtime.args[n]) for n in ("B", "S1", "N1", "SPARSE_COUNT", "BM")
        )
        logical = b * s1 * count * (576 + heads * (576 + 3 + 512))
        executed = b * s1 * count * (576 + cdiv(heads, bm) * bm * (576 + 3 + 512))
        return WorkEstimate(
            logical,
            executed,
            executed // max(runtime.tilecnt, 1),
            executed - logical,
        )

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        head_groups = int(resolved.runtime.args["HEAD_GROUPS"])
        s1 = int(resolved.runtime.args["S1"])
        bm = int(resolved.runtime.args["BM"])
        n1 = int(resolved.runtime.args["N1"])
        query_linear, head_group = divmod(int(tile_id), head_groups)
        batch, query = divmod(query_linear, s1)
        h_start = head_group * bm
        h_extent = min(bm, max(0, n1 - h_start))
        shape = tuple(int(v) for v in tensor.shape)
        if role == "output":
            return TileFootprint((batch, query, h_start, 0), (1, 1, h_extent, shape[3]))
        if role == "input" and index == 1:
            return TileFootprint((batch, query, 0, 0), (1, 1, shape[2], shape[3]))
        if role == "input" and index == 2:
            return TileFootprint((batch, query, h_start, 0), (1, 1, h_extent, shape[3]))
        if role == "input" and index == 3:
            return TileFootprint((batch,), (1,))
        if role == "input" and index == 4 and len(shape) == 2:
            return TileFootprint((batch, 0), (1, shape[1]))
        return TileFootprint.whole(tensor)


@dataclass(frozen=True)
class KvQuantSparseFlashAttentionStreamingSpec(KvQuantSparseFlashAttentionSpec):
    """Alias keeping the legacy streaming tiling spec key registered."""

    key = "kv_quant_sparse_flash_attention.streaming_query"


KV_QUANT_SPARSE_FLASH_ATTENTION = KvQuantSparseFlashAttentionSpec()
KV_QUANT_SPARSE_FLASH_ATTENTION_STREAMING = KvQuantSparseFlashAttentionStreamingSpec()

TILING_SPECS = (
    KV_QUANT_SPARSE_PREPARE,
    KV_QUANT_SPARSE_QK_CUBE,
    KV_QUANT_SPARSE_SOFTMAX,
    KV_QUANT_SPARSE_PV_CUBE,
    KV_QUANT_SPARSE_FLASH_ATTENTION,
    KV_QUANT_SPARSE_FLASH_ATTENTION_STREAMING,
)
