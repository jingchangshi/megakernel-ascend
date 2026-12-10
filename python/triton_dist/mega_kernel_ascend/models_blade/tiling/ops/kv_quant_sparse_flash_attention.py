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
class KvQuantSparseFlashAttentionSpec(FixedInnerBlockSpec):
    """One mixed Cube/two-Vector task per query token through C2."""

    key = "kv_quant_sparse_flash_attention.query"
    policy_version = "gm_v0_c1_v1_c2_coarse_qk_pa_v2"
    contract = TilingContract(
        packed_layout=PackedLayout(fields=(
            "B", "S1", "KV_CAPACITY", "SPARSE_COUNT", "TILE_RECORDS", "RECORD_BLOCKS",
            "N1", "HEAD_BLOCKS", "SPARSE_BLOCKS", "SPARSE_MODE",
            "PV_HEAD_BLOCKS", "OUTPUT_BLOCKS", "TILE_SPARSE", "BLOCK_SIZE", "MAX_BLOCKS",
        )),
        inner_block_fields=frozenset({"BLOCK_D", "BLOCK_ROPE", "BLOCK_M", "BLOCK_N", "BLOCK_K", "BLOCK_S",
                                      "PV_BLOCK_M", "PV_BLOCK_N", "PV_BLOCK_K"}),
        tile_geometry_fields=frozenset({"TILE_RECORDS", "TILE_SPARSE"}),
    )
    # The dispatch unit owns one Cube core and its paired Vector workers.
    engine = "aic"
    buffer_depths = MappingProxyType({"ub": 1, "l1": 2, "l0a": 2, "l0b": 2, "l0c": 1})
    default_configs = ()
    fixed_inner_block = MappingProxyType({
        **KV_QUANT_SPARSE_PREPARE.fixed_inner_block,
        **KV_QUANT_SPARSE_QK_CUBE.fixed_inner_block,
        **KV_QUANT_SPARSE_SOFTMAX.fixed_inner_block,
        **{"PV_" + name: value for name, value in KV_QUANT_SPARSE_PV_CUBE.fixed_inner_block.items()},
    })

    def _default_geometry(self, problem):
        sparse_count = int(problem.inputs[1].shape[-1])
        return {**KV_QUANT_SPARSE_PREPARE._default_geometry(problem),
                "TILE_SPARSE": 64 if sparse_count >= 2048 else 16}

    def _geometry_candidates(self, problem, inner_block):
        return (self._default_geometry(problem),)

    def resolve(self, problem, selection):
        key, sparse, query, _, block_table = problem.inputs
        b, s1, n1 = (int(v) for v in query.shape[:3])
        sparse_count = int(sparse.shape[-1])
        layout_kv = str(problem.semantic_attrs.get("layout_kv", "BSND"))
        block_size = int(problem.semantic_attrs.get("block_size", 0))
        max_blocks = int(block_table.shape[1]) if layout_kv == "PA_BSND" else 1
        kv_capacity = max_blocks * block_size if layout_kv == "PA_BSND" else int(key.shape[1])
        records = int(selection.tile_geometry["TILE_RECORDS"])
        if records <= 0:
            raise ValueError("fused KV sparse attention requires positive TILE_RECORDS")
        bm, bn = (int(selection.inner_block[n]) for n in ("BLOCK_M", "BLOCK_N"))
        tile_sparse = int(selection.tile_geometry["TILE_SPARSE"])
        if tile_sparse < bn or tile_sparse % bn:
            raise ValueError("fused TILE_SPARSE must be a positive multiple of BLOCK_N")
        return RuntimeTiling(args={
            "B": b, "S1": s1, "KV_CAPACITY": kv_capacity,
            "SPARSE_COUNT": sparse_count, "TILE_RECORDS": records,
            "RECORD_BLOCKS": cdiv(sparse_count, records),
            "N1": n1,
            "HEAD_BLOCKS": cdiv(n1, bm), "SPARSE_BLOCKS": cdiv(sparse_count, tile_sparse),
            "SPARSE_MODE": int(problem.semantic_attrs["sparse_mode"]),
            "PV_HEAD_BLOCKS": cdiv(n1, int(selection.inner_block["PV_BLOCK_M"])),
            "OUTPUT_BLOCKS": cdiv(512, int(selection.inner_block["PV_BLOCK_N"])),
            "TILE_SPARSE": tile_sparse, "BLOCK_SIZE": block_size,
            "MAX_BLOCKS": max_blocks,
        }, tilecnt=b * s1)

    def estimate_resources(self, problem, inner_block):
        cube = KV_QUANT_SPARSE_QK_CUBE.estimate_resources(problem, inner_block)
        pv = KV_QUANT_SPARSE_PV_CUBE.estimate_resources(
            problem, {name: inner_block["PV_" + name] for name in ("BLOCK_M", "BLOCK_N", "BLOCK_K")},
        )
        prepare = KV_QUANT_SPARSE_PREPARE.estimate_resources(problem, inner_block)
        softmax = KV_QUANT_SPARSE_SOFTMAX.estimate_resources(problem, inner_block)
        return ResourceEstimate(
            engine=self.engine, ub_bytes=prepare.ub_bytes + softmax.ub_bytes,
            l1_bytes=max(cube.l1_bytes, pv.l1_bytes), l0a_bytes=max(cube.l0a_bytes, pv.l0a_bytes),
            l0b_bytes=max(cube.l0b_bytes, pv.l0b_bytes), l0c_bytes=max(cube.l0c_bytes, pv.l0c_bytes),
            aic_parallelism_limit=cube.aic_parallelism_limit,
            aiv_parallelism_limit=softmax.aiv_parallelism_limit,
        )

    def estimate_work(self, problem, selection, runtime):
        b, s1, heads, count = (int(runtime.args[n]) for n in ("B", "S1", "N1", "SPARSE_COUNT"))
        bm, bn = (int(selection.inner_block[n]) for n in ("BLOCK_M", "BLOCK_N"))
        pm, pn, pk = (int(selection.inner_block[n]) for n in ("PV_BLOCK_M", "PV_BLOCK_N", "PV_BLOCK_K"))
        logical = b * s1 * count * (576 + heads * (576 + 3 + 512))
        tile_sparse = int(selection.tile_geometry["TILE_SPARSE"])
        executed = b * s1 * (count * (576 + heads * 3) + cdiv(heads, bm) * bm * cdiv(count, tile_sparse) * tile_sparse * 576)
        executed += b * s1 * cdiv(heads, pm) * pm * cdiv(512, pn) * pn * cdiv(count, pk) * pk
        return WorkEstimate(logical, executed, executed // max(runtime.tilecnt, 1), executed - logical)

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        batch, query = divmod(int(tile_id), int(resolved.runtime.args["S1"]))
        shape = tuple(int(v) for v in tensor.shape)
        if role == "output" or (role == "input" and index in (1, 2)):
            return TileFootprint((batch, query, 0, 0), (1, 1, shape[2], shape[3]))
        if role == "input" and index == 3:
            return TileFootprint((batch,), (1,))
        if role == "input" and index == 4 and len(shape) == 2:
            return TileFootprint((batch, 0), (1, shape[1]))
        return TileFootprint.whole(tensor)


@dataclass(frozen=True)
class KvQuantSparseFlashAttentionStreamingSpec(KvQuantSparseFlashAttentionSpec):
    """Use one mixed task per query token with on-chip QK, softmax and PV."""

    key = "kv_quant_sparse_flash_attention.streaming_query"
    policy_version = "streaming_qk_softmax_pv_v1"
    fixed_inner_block = MappingProxyType({
        **KvQuantSparseFlashAttentionSpec.fixed_inner_block,
        # The 32 QK heads split into 16 rows per Vector worker. The 128-key
        # QK tile also serves as the fused PV reduction dimension.
        "BLOCK_M": 32,
        "BLOCK_N": 128,
        "PV_BLOCK_K": 128,
    })

    def _default_geometry(self, problem):
        return {
            **KV_QUANT_SPARSE_PREPARE._default_geometry(problem),
            "TILE_SPARSE": 128,
        }

    def estimate_resources(self, problem, inner_block):
        cube = KV_QUANT_SPARSE_QK_CUBE.estimate_resources(problem, inner_block)
        pv = KV_QUANT_SPARSE_PV_CUBE.estimate_resources(
            problem, {name: inner_block["PV_" + name] for name in ("BLOCK_M", "BLOCK_N", "BLOCK_K")},
        )
        pm = int(inner_block["PV_BLOCK_M"])
        pk = int(inner_block["PV_BLOCK_K"])
        prepare = KV_QUANT_SPARSE_PREPARE.estimate_resources(problem, inner_block)
        softmax = KV_QUANT_SPARSE_SOFTMAX.estimate_resources(problem, inner_block)
        return ResourceEstimate(
            engine=self.engine,
            # Includes an FP32 score tile and running-max/running-sum state.
            ub_bytes=prepare.ub_bytes + softmax.ub_bytes + pm * pk * 4 + 2 * pm * 4,
            # One extra probability tile per Vector worker.
            l1_bytes=max(cube.l1_bytes, pv.l1_bytes) + 2 * pm * pk * 2,
            l0a_bytes=max(cube.l0a_bytes, pv.l0a_bytes),
            l0b_bytes=max(cube.l0b_bytes, pv.l0b_bytes),
            # Two PV accumulators remain live while QK streams.
            l0c_bytes=cube.l0c_bytes + 2 * pv.l0c_bytes,
            aic_parallelism_limit=cube.aic_parallelism_limit,
            aiv_parallelism_limit=softmax.aiv_parallelism_limit,
        )

    def estimate_work(self, problem, selection, runtime):
        b, s1, heads, count = (int(runtime.args[n]) for n in ("B", "S1", "N1", "SPARSE_COUNT"))
        bm = int(selection.inner_block["BLOCK_M"])
        pm, pn, pk = (int(selection.inner_block[n]) for n in ("PV_BLOCK_M", "PV_BLOCK_N", "PV_BLOCK_K"))
        tile_sparse = int(selection.tile_geometry["TILE_SPARSE"])
        logical = b * s1 * count * (576 + heads * (576 + 3 + 512))
        padded_qk = cdiv(heads, bm) * bm * cdiv(count, tile_sparse) * tile_sparse * 576
        output_blocks = cdiv(512, pn)
        executed = b * s1 * (
            count * 576
            + output_blocks * (heads * count * 6 + 2 * padded_qk)
            + cdiv(heads, pm) * pm * output_blocks * pn * cdiv(count, pk) * pk
        )
        return WorkEstimate(logical, executed, executed // max(runtime.tilecnt, 1), executed - logical)

    def tile_footprint(self, resolved, tile_id, tensor, *, role="input", index=0):
        # The private PV accumulator and denominator occupy separate planes.
        if role == "output" and index == 4:
            return TileFootprint.whole(tensor)
        return super().tile_footprint(resolved, tile_id, tensor, role=role, index=index)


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
