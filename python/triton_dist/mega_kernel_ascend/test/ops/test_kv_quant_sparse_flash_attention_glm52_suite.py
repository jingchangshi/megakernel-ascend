# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Standalone GLM 5.2 precision & perf suite for kv_quant_sparse_flash_attention.

Benchmarks and validates AscendC (``make_ascendc_kv_quant_sparse_flash_attention``)
vs Blade Triton (``make_kv_quant_sparse_flash_attention``) independently of
full-model bringup across GLM 5.2 MLA-absorb decode and prefill workloads derived
from :class:`ModelArgsGLM5`.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any, Optional, Sequence

import torch

from triton_dist.mega_kernel_ascend.models_blade.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.model_args import (
    ModelArgsGLM5,
)
from triton_dist.mega_kernel_ascend.models_blade.tiling import (
    HardwareProfile,
    TilingOptions,
)


BACKENDS = ("ascendc", "triton")
LATENT_DIM = 512
ROPE_DIM = 64
QUERY_DIM = LATENT_DIM + ROPE_DIM
PACKED_K_DIM = 656
SCALE_GROUPS = 4
SCALE_GROUP_DIM = LATENT_DIM // SCALE_GROUPS
QUERY_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16}
ASCENDC_QUERY_DTYPE_CODE = {"float16": 1, "bfloat16": 2}
ASCENDC_KEY_DTYPE_CODE = {"float8_e4m3fn": 3, "hifloat8": 4, "int8": 5}
DEFAULT_REPORT_PATH = (
    Path.home()
    / ".cache"
    / "megakernel_kv_quant_sparse_flash_attention"
    / "latest_suite_report.json"
)


@dataclass(frozen=True)
class Glm52SparseAttentionScenario:
    """Frozen GLM 5.2 kv_quant_sparse_flash_attention workload specification."""

    name: str
    layers: int
    batch: int
    q_seq: int
    heads: int
    kv_capacity: int
    sparse_count: int
    block_size: int
    layout_kv: str
    sparse_mode: int
    query_dtype: str
    key_dtype: str
    scale_value: float
    actual_kv_override: Optional[tuple[int, ...]] = None

    @property
    def max_blocks_per_batch(self) -> int:
        if self.layout_kv == "PA_BSND":
            return (self.kv_capacity + self.block_size - 1) // self.block_size
        return 1

    @property
    def query_shape(self) -> tuple[int, int, int, int]:
        return (self.batch, self.q_seq, self.heads, QUERY_DIM)

    @property
    def key_shape(self) -> tuple[int, int, int, int]:
        if self.layout_kv == "PA_BSND":
            return (
                self.batch * self.max_blocks_per_batch,
                self.block_size,
                1,
                PACKED_K_DIM,
            )
        return (self.batch, self.kv_capacity, 1, PACKED_K_DIM)

    @property
    def sparse_shape(self) -> tuple[int, int, int, int]:
        return (self.batch, self.q_seq, 1, self.sparse_count)

    @property
    def output_shape(self) -> tuple[int, int, int, int]:
        return (self.batch, self.q_seq, self.heads, LATENT_DIM)

    @property
    def effective_kv_flops_per_layer(self) -> int:
        # Per query token & head: QK (576 * sparse) + PV (sparse * 512) MACs * 2
        return 2 * self.batch * self.q_seq * self.heads * self.sparse_count * (
            QUERY_DIM + LATENT_DIM
        )

    @classmethod
    def from_model_args(
        cls,
        *,
        name: str,
        layers: int = 1,
        batch: int = 1,
        q_seq: int = 1,
        tp_size: Optional[int] = 2,
        heads_override: Optional[int] = None,
        kv_capacity: int = 4096,
        sparse_count: Optional[int] = None,
        block_size: int = 128,
        layout_kv: str = "PA_BSND",
        sparse_mode: int = 3,
        query_dtype: str = "bfloat16",
        key_dtype: str = "float8_e4m3fn",
        scale_value: Optional[float] = None,
        actual_kv_override: Optional[tuple[int, ...]] = None,
        args: Optional[ModelArgsGLM5] = None,
    ) -> "Glm52SparseAttentionScenario":
        cfg = args or ModelArgsGLM5()
        if layers <= 0 or batch <= 0 or q_seq <= 0 or kv_capacity <= 0:
            raise ValueError("layers, batch, q_seq, and kv_capacity must be positive")
        if heads_override is not None:
            heads = int(heads_override)
        else:
            if tp_size is None or cfg.num_attention_heads % int(tp_size) != 0:
                raise ValueError(f"invalid tp_size={tp_size}")
            heads = int(cfg.num_attention_heads) // int(tp_size)
        topk = int(cfg.index_topk if sparse_count is None else sparse_count)
        if topk <= 0 or heads <= 0:
            raise ValueError("heads and sparse_count must be positive")
        if layout_kv not in ("PA_BSND", "BSND"):
            raise ValueError(f"unsupported layout_kv: {layout_kv}")
        eff_block_size = int(block_size) if layout_kv == "PA_BSND" else 0
        if layout_kv == "PA_BSND" and (eff_block_size <= 0 or eff_block_size % 16 != 0):
            raise ValueError(f"PA_BSND block_size must be a positive multiple of 16, got {eff_block_size}")
        if sparse_mode not in (0, 3):
            raise ValueError(f"sparse_mode must be 0 or 3, got {sparse_mode}")
        if query_dtype not in QUERY_DTYPES:
            raise ValueError(f"unsupported query_dtype: {query_dtype}")
        if key_dtype not in ("float8_e4m3fn", "int8"):
            raise ValueError(f"unsupported key_dtype: {key_dtype}")
        scale = float(cfg.qk_head_dim ** -0.5 if scale_value is None else scale_value)
        if not math.isfinite(scale) or scale < 0.0:
            raise ValueError(f"invalid scale_value: {scale!r}")
        if actual_kv_override is not None and len(actual_kv_override) != batch:
            raise ValueError("actual_kv_override length must match batch")
        return cls(
            name=name,
            layers=int(layers),
            batch=int(batch),
            q_seq=int(q_seq),
            heads=heads,
            kv_capacity=int(kv_capacity),
            sparse_count=topk,
            block_size=eff_block_size,
            layout_kv=layout_kv,
            sparse_mode=int(sparse_mode),
            query_dtype=query_dtype,
            key_dtype=key_dtype,
            scale_value=scale,
            actual_kv_override=tuple(int(x) for x in actual_kv_override) if actual_kv_override is not None else None,
        )


def build_glm52_scenarios(args: Optional[ModelArgsGLM5] = None) -> tuple[Glm52SparseAttentionScenario, ...]:
    """GLM 5.2 decode/prefill scenarios (prefill T=120, decode B=1..32, TP1/TP2, multi-layer)."""
    cfg = args or ModelArgsGLM5()
    return (
        Glm52SparseAttentionScenario.from_model_args(
            name="glm52_prefill_tp2_120", layers=1, batch=1, q_seq=120, tp_size=2, kv_capacity=4096, args=cfg,
        ),
        Glm52SparseAttentionScenario.from_model_args(
            name="glm52_prefill_tp1_120", layers=1, batch=1, q_seq=120, tp_size=1, kv_capacity=4096, args=cfg,
        ),
        Glm52SparseAttentionScenario.from_model_args(
            name="glm52_decode_tp2_b1", layers=1, batch=1, q_seq=1, tp_size=2, kv_capacity=4096, args=cfg,
        ),
        Glm52SparseAttentionScenario.from_model_args(
            name="glm52_decode_tp2_b16", layers=1, batch=16, q_seq=1, tp_size=2, kv_capacity=4096, args=cfg,
        ),
        Glm52SparseAttentionScenario.from_model_args(
            name="glm52_decode_tp2_b32", layers=1, batch=32, q_seq=1, tp_size=2, kv_capacity=4096, args=cfg,
        ),
        Glm52SparseAttentionScenario.from_model_args(
            name="glm52_decode_tp1_b16", layers=1, batch=16, q_seq=1, tp_size=1, kv_capacity=4096, args=cfg,
        ),
        Glm52SparseAttentionScenario.from_model_args(
            name="glm52_decode_tp1_b32", layers=1, batch=32, q_seq=1, tp_size=1, kv_capacity=4096, args=cfg,
        ),
        Glm52SparseAttentionScenario.from_model_args(
            name="glm52_short_kv_causal", layers=1, batch=1, q_seq=8, tp_size=2,
            kv_capacity=128, sparse_count=2048, actual_kv_override=(8,), args=cfg,
        ),
        Glm52SparseAttentionScenario.from_model_args(
            name="glm52_tail_sparse_pa", layers=1, batch=2, q_seq=3, tp_size=1,
            kv_capacity=384, sparse_count=2048, actual_kv_override=(300, 195), args=cfg,
        ),
        Glm52SparseAttentionScenario.from_model_args(
            name="glm52_heads128_decode", layers=1, batch=16, q_seq=1, heads_override=128, kv_capacity=4096, args=cfg,
        ),
        Glm52SparseAttentionScenario.from_model_args(
            name="glm52_32layer_tp2_120", layers=32, batch=1, q_seq=120, tp_size=2, kv_capacity=4096, args=cfg,
        ),
        Glm52SparseAttentionScenario.from_model_args(
            name="glm52_78layer_tp2_decode_b16", layers=78, batch=16, q_seq=1, tp_size=2, kv_capacity=4096, args=cfg,
        ),
        Glm52SparseAttentionScenario.from_model_args(
            name="glm52_bf16_int8_decode", layers=1, batch=4, q_seq=1, tp_size=2,
            kv_capacity=2048, key_dtype="int8", args=cfg,
        ),
        Glm52SparseAttentionScenario.from_model_args(
            name="glm52_fp16_fp8_bsnd", layers=1, batch=2, q_seq=4, tp_size=2,
            kv_capacity=2048, layout_kv="BSND", sparse_mode=0, query_dtype="float16", args=cfg,
        ),
    )


GLM52_SCENARIOS: tuple[Glm52SparseAttentionScenario, ...] = build_glm52_scenarios()


def _effective_counts(
    actual_kv: torch.Tensor,
    q_seq: int,
    sparse_count: int,
    sparse_mode: int,
) -> torch.Tensor:
    counts = actual_kv[:, None].expand(actual_kv.shape[0], q_seq).clamp(0, sparse_count)
    if sparse_mode == 3:
        q_pos = torch.arange(q_seq, dtype=torch.int32)[None, :]
        counts = (actual_kv[:, None] - q_seq + q_pos + 1).clamp(0, sparse_count)
    return counts


def build_cpu_case(
    scenario: Glm52SparseAttentionScenario,
    *,
    seed: int = 2026,
) -> dict[str, Any]:
    """Construct deterministic GLM 5.2 sparse attention inputs and packed KV cache on CPU."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q_dtype = QUERY_DTYPES[scenario.query_dtype]
    b, s1, h = scenario.batch, scenario.q_seq, scenario.heads
    cap, sp = scenario.kv_capacity, scenario.sparse_count

    query = (torch.randn(scenario.query_shape, generator=gen, dtype=torch.float32) * 0.125).to(q_dtype)

    if scenario.key_dtype == "int8":
        quant_raw = torch.randint(-64, 65, (b, cap, LATENT_DIM), generator=gen, dtype=torch.int8)
        quant_bytes = quant_raw.view(torch.uint8)
    else:
        fp8_tensor = (torch.randn(b, cap, LATENT_DIM, generator=gen, dtype=torch.float32) * 1.5).clamp(
            -224.0, 224.0
        ).to(torch.float8_e4m3fn)
        quant_bytes = fp8_tensor.view(torch.uint8)

    rope = (torch.randn(b, cap, ROPE_DIM, generator=gen, dtype=torch.float32) * 0.25).to(q_dtype)
    scales = (torch.rand(b, cap, SCALE_GROUPS, generator=gen, dtype=torch.float32) * 0.05 + 0.01)

    packed_logical = torch.empty((b, cap, PACKED_K_DIM), dtype=torch.uint8)
    packed_logical[..., :LATENT_DIM] = quant_bytes
    packed_logical[..., LATENT_DIM:640] = rope.view(torch.uint8).reshape(b, cap, ROPE_DIM * 2)
    packed_logical[..., 640:PACKED_K_DIM] = scales.view(torch.uint8).reshape(b, cap, SCALE_GROUPS * 4)

    actual_q = torch.full((b,), s1, dtype=torch.int32)
    if scenario.actual_kv_override is not None:
        actual_kv = torch.tensor(scenario.actual_kv_override, dtype=torch.int32)
    else:
        actual_kv = torch.full((b,), cap, dtype=torch.int32)

    if scenario.layout_kv == "PA_BSND":
        bs = scenario.block_size
        max_blocks = scenario.max_blocks_per_batch
        phys_blocks = b * max_blocks
        perm = torch.randperm(phys_blocks, generator=gen, dtype=torch.int32)
        block_table = perm.view(b, max_blocks).contiguous()
        logical_padded = packed_logical
        if cap < max_blocks * bs:
            pad_slots = max_blocks * bs - cap
            logical_padded = torch.cat(
                [packed_logical, torch.zeros((b, pad_slots, PACKED_K_DIM), dtype=torch.uint8)],
                dim=1,
            )
        key_u8 = torch.zeros((phys_blocks, bs, 1, PACKED_K_DIM), dtype=torch.uint8)
        for bi in range(b):
            for lb in range(max_blocks):
                pb = int(block_table[bi, lb])
                start = lb * bs
                key_u8[pb, :, 0, :] = logical_padded[bi, start:start + bs]
    else:
        block_table = torch.zeros((b, 1), dtype=torch.int32)
        key_u8 = packed_logical.unsqueeze(2).contiguous()

    counts = _effective_counts(actual_kv, s1, sp, scenario.sparse_mode)
    sparse = torch.zeros((b, s1, 1, sp), dtype=torch.int32)
    for bi in range(b):
        kv_len = max(1, int(actual_kv[bi]))
        for qi in range(s1):
            eff = int(counts[bi, qi])
            if eff <= 0:
                continue
            limit = kv_len if scenario.sparse_mode == 0 else max(1, min(kv_len, kv_len - s1 + qi + 1))
            if limit <= eff:
                idx = (torch.arange(eff, dtype=torch.int32) * 7 + qi * 3 + bi * 5) % limit
            else:
                # Deterministic pseudo-random unique selection inside causal window
                step = 31 if math.gcd(31, limit) == 1 else 1
                idx = (torch.arange(eff, dtype=torch.int32) * step + qi * 13 + bi * 17) % limit
            sparse[bi, qi, 0, :eff] = idx

    return {
        "query": query,
        "key_u8": key_u8,
        "packed_logical_u8": packed_logical,
        "sparse_indices": sparse,
        "block_table": block_table,
        "actual_q": actual_q,
        "actual_kv": actual_kv,
    }


def golden_kv_quant_sparse_flash_attention(
    query: torch.Tensor,
    packed_logical_u8: torch.Tensor,
    sparse_indices: torch.Tensor,
    actual_kv: torch.Tensor,
    *,
    scale_value: float,
    sparse_mode: int,
    key_dtype: str,
) -> torch.Tensor:
    """FP32 reference matching AscendC MLA kv_quant_sparse_flash_attention semantics."""
    b, s1, h, _ = query.shape
    sp = sparse_indices.shape[-1]
    q_dtype = query.dtype
    if key_dtype == "int8":
        quant = packed_logical_u8[..., :LATENT_DIM].contiguous().view(torch.int8).float()
    else:
        quant = packed_logical_u8[..., :LATENT_DIM].contiguous().view(torch.float8_e4m3fn).float()
    scales = packed_logical_u8[..., 640:PACKED_K_DIM].contiguous().view(torch.float32)
    dequant_lat = (quant * scales.repeat_interleave(SCALE_GROUP_DIM, dim=-1)).to(q_dtype).float()
    dequant_rope = packed_logical_u8[..., LATENT_DIM:640].contiguous().view(q_dtype).float()

    counts = _effective_counts(actual_kv, s1, sp, sparse_mode)
    q_f32 = query.float()
    out = torch.zeros((b, s1, h, LATENT_DIM), dtype=q_dtype)

    for bi in range(b):
        for qi in range(s1):
            eff = int(counts[bi, qi])
            if eff <= 0:
                continue
            tokens = sparse_indices[bi, qi, 0, :eff].long()
            valid = (tokens >= 0) & (tokens < dequant_lat.shape[1])
            safe_tokens = tokens.clamp(0, dequant_lat.shape[1] - 1)
            k_lat = dequant_lat[bi, safe_tokens]
            k_rope = dequant_rope[bi, safe_tokens]
            qh = q_f32[bi, qi]  # [H, 576]
            logits = (qh[:, :LATENT_DIM] @ k_lat.T + qh[:, LATENT_DIM:] @ k_rope.T) * float(scale_value)
            logits = logits.masked_fill(~valid[None, :], -float("inf"))
            probs = torch.softmax(logits, dim=-1).masked_fill(~valid[None, :], 0.0).to(q_dtype).float()
            out[bi, qi] = (probs @ k_lat).to(q_dtype)
    return out


@dataclass(frozen=True)
class SparseAttentionPrecisionReport:
    """Precision summary comparing device outputs against a reference tensor."""

    passed: bool
    max_abs: float
    mean_abs: float
    rel_l2: float
    pass_rate: float
    empty_row_zero: bool
    guard_ok: bool
    total_elements: int


def evaluate_sparse_attention_precision(
    actual: torch.Tensor,
    reference: torch.Tensor,
    *,
    actual_kv: torch.Tensor,
    sparse_count: int,
    sparse_mode: int,
    q_seq: int,
    query_dtype: torch.dtype,
    guard_ok: bool = True,
) -> SparseAttentionPrecisionReport:
    """Evaluate output accuracy, finiteness, causal empty rows, and guard integrity."""
    got = actual.detach().cpu().float()
    ref = reference.detach().cpu().float()
    finite = bool(torch.isfinite(got).all())
    if query_dtype == torch.float16:
        rtol, atol = 0.005, 5e-4
    else:
        rtol, atol = 0.016, 2e-3

    diff = (got - ref).abs()
    max_abs = float(diff.max().item()) if got.numel() > 0 else 0.0
    mean_abs = float(diff.mean().item()) if got.numel() > 0 else 0.0
    ref_norm = float(torch.linalg.vector_norm(ref).item())
    diff_norm = float(torch.linalg.vector_norm(diff).item())
    rel_l2 = (diff_norm / ref_norm) if ref_norm > 0 else diff_norm

    close = torch.isfinite(got) & (diff <= (atol + rtol * ref.abs()))
    pass_rate = float(close.float().mean().item()) if got.numel() > 0 else 1.0

    counts = _effective_counts(actual_kv.detach().cpu(), q_seq, sparse_count, sparse_mode)
    empty_mask = counts <= 0
    if bool(empty_mask.any()):
        empty_row_zero = bool((got[empty_mask] == 0).all())
    else:
        empty_row_zero = True

    passed = bool(finite and pass_rate >= 0.995 and rel_l2 <= (0.01 if query_dtype == torch.float16 else 0.025) and empty_row_zero and guard_ok)
    return SparseAttentionPrecisionReport(
        passed=passed,
        max_abs=round(max_abs, 6),
        mean_abs=round(mean_abs, 6),
        rel_l2=round(rel_l2, 6),
        pass_rate=round(pass_rate, 6),
        empty_row_zero=empty_row_zero,
        guard_ok=guard_ok,
        total_elements=int(got.numel()),
    )


def allocate_layer_tensors(
    scenario: Glm52SparseAttentionScenario,
    *,
    num_layers: int,
    backend: str,
    device: str | torch.device,
    seed: int = 2026,
    triton_scratch_mode: str = "per_layer",
) -> tuple[dict[str, Any], list[dict[str, torch.Tensor]]]:
    """Allocate per-layer inputs, KV caches, and guarded output buffers on ``device``."""
    cpu_data = build_cpu_case(scenario, seed=seed)
    query = cpu_data["query"].to(device=device)
    sparse_indices = cpu_data["sparse_indices"].to(device=device)
    block_table = cpu_data["block_table"].to(device=device)
    actual_q = cpu_data["actual_q"].to(device=device)
    actual_kv = cpu_data["actual_kv"].to(device=device)
    key_base_u8 = cpu_data["key_u8"].to(device=device)
    q_dtype = QUERY_DTYPES[scenario.query_dtype]

    if backend == "ascendc":
        key_dev = (
            key_base_u8.view(torch.float8_e4m3fn)
            if scenario.key_dtype == "float8_e4m3fn"
            else key_base_u8.view(torch.int8)
        )
    else:
        key_dev = key_base_u8.view(torch.int8)

    shared_scratch: Optional[tuple[torch.Tensor, ...]] = None
    if backend == "triton" and triton_scratch_mode == "shared":
        b, s1, h = scenario.batch, scenario.q_seq, scenario.heads
        sp = scenario.sparse_count
        shared_scratch = (
            torch.empty((b, s1, sp, QUERY_DIM), dtype=q_dtype, device=device),
            torch.empty((b, s1, sp, LATENT_DIM), dtype=q_dtype, device=device),
            torch.empty((b, s1, h, sp), dtype=torch.float32, device=device),
            torch.empty((b, s1, h, sp), dtype=q_dtype, device=device),
        )

    guard = 256
    out_numel = int(math.prod(scenario.output_shape))
    layers_io: list[dict[str, torch.Tensor]] = []
    for layer_idx in range(num_layers):
        backing = torch.full((out_numel + 2 * guard,), 7.0, dtype=q_dtype, device=device)
        out = backing[guard:-guard].view(scenario.output_shape)
        out.fill_(-1.0)
        entry: dict[str, torch.Tensor] = {
            "query": query,
            "key": key_dev,
            "sparse_indices": sparse_indices,
            "block_table": block_table,
            "actual_q": actual_q,
            "actual_kv": actual_kv,
            "out": out,
            "out_backing": backing,
        }
        if backend == "ascendc":
            entry["workspace"] = torch.empty((1,), dtype=torch.uint8, device=device)
        else:
            if shared_scratch is not None:
                sk, sv, sc, pr = shared_scratch
            else:
                b, s1, h = scenario.batch, scenario.q_seq, scenario.heads
                sp = scenario.sparse_count
                sk = torch.empty((b, s1, sp, QUERY_DIM), dtype=q_dtype, device=device)
                sv = torch.empty((b, s1, sp, LATENT_DIM), dtype=q_dtype, device=device)
                sc = torch.empty((b, s1, h, sp), dtype=torch.float32, device=device)
                pr = torch.empty((b, s1, h, sp), dtype=q_dtype, device=device)
            entry["selected_k"] = sk
            entry["selected_v"] = sv
            entry["scores"] = sc
            entry["probabilities"] = pr
        layers_io.append(entry)
    return cpu_data, layers_io


def build_backend_graph(
    *,
    backend: str,
    scenario: Glm52SparseAttentionScenario,
    layers_io: Sequence[dict[str, torch.Tensor]],
    hardware: Optional[HardwareProfile] = None,
    prune_tiling: bool = True,
) -> tuple[ModelBuilder, list[int]]:
    """Register an N-layer kv_quant_sparse_flash_attention graph for ``ascendc`` or ``triton``."""
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; expected {BACKENDS}")
    builder = ModelBuilder(
        tiling_options=TilingOptions(prune=prune_tiling),
        hardware=hardware or HardwareProfile.pinned("950"),
        mix_mode="mix",
    )
    op_ids: list[int] = []
    try:
        for layer_id, io in enumerate(layers_io):
            if backend == "ascendc":
                q_code = ASCENDC_QUERY_DTYPE_CODE[scenario.query_dtype]
                k_code = ASCENDC_KEY_DTYPE_CODE[scenario.key_dtype]
                op_id = builder.make_ascendc_kv_quant_sparse_flash_attention(
                    io["query"],
                    io["key"],
                    io["key"],
                    io["sparse_indices"],
                    io["block_table"],
                    io["actual_q"],
                    io["actual_kv"],
                    io["out"],
                    io["workspace"],
                    layer_id=layer_id,
                    layout_query="BSND",
                    layout_kv=scenario.layout_kv,
                    scale_value=float(scenario.scale_value),
                    sparse_mode=int(scenario.sparse_mode),
                    query_dtype=q_code,
                    key_dtype=k_code,
                    output_dtype=q_code,
                    is_ascend_950=1,
                    attention_mode=2,
                    key_quant_mode=2,
                    value_quant_mode=2,
                    quant_scale_repo_mode=1,
                    tile_size=128,
                    rope_head_dim=ROPE_DIM,
                    sparse_block_size=1,
                )
            else:
                op_id = builder.make_kv_quant_sparse_flash_attention(
                    io["query"],
                    io["key"],
                    io["sparse_indices"],
                    io["actual_kv"],
                    io["selected_k"],
                    io["selected_v"],
                    io["scores"],
                    io["probabilities"],
                    io["out"],
                    scale_value=float(scenario.scale_value),
                    sparse_mode=int(scenario.sparse_mode),
                    key_dtype=scenario.key_dtype,
                    block_table=io["block_table"],
                    layout_kv=scenario.layout_kv,
                    block_size=scenario.block_size,
                )
            op_ids.append(op_id)
    except Exception:
        builder.finalize()
        raise
    return builder, op_ids


def _summarize_timings(
    times_ms: Sequence[float],
    *,
    scenario: Glm52SparseAttentionScenario,
    num_layers: int,
) -> dict[str, float]:
    ordered = sorted(float(t) * 1000.0 for t in times_ms)
    n = len(ordered)
    mean_us = sum(ordered) / n
    median_us = ordered[n // 2] if n % 2 == 1 else 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])
    p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))
    p95_us = ordered[p95_idx]
    per_layer_us = mean_us / num_layers
    total_flops = scenario.effective_kv_flops_per_layer * num_layers
    mean_s = mean_us * 1e-6
    return {
        "mean_us": round(mean_us, 3),
        "median_us": round(median_us, 3),
        "p95_us": round(p95_us, 3),
        "min_us": round(ordered[0], 3),
        "max_us": round(ordered[-1], 3),
        "per_layer_us": round(per_layer_us, 3),
        "tflops": round((total_flops / mean_s) / 1e12, 3) if mean_s > 0 else 0.0,
    }


def run_backend_benchmark(
    *,
    backend: str,
    scenario: Glm52SparseAttentionScenario,
    device_id: int,
    warmup: int,
    iters: int,
    seed: int,
    triton_scratch_mode: str = "per_layer",
    golden_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Compile, verify accuracy, and benchmark one backend on NPU."""
    device = f"npu:{device_id}"
    num_layers = scenario.layers
    cpu_data, layers_io = allocate_layer_tensors(
        scenario,
        num_layers=num_layers,
        backend=backend,
        device=device,
        seed=seed,
        triton_scratch_mode=triton_scratch_mode,
    )

    if golden_path is not None and golden_path.is_file():
        ref_cpu = torch.load(golden_path, map_location="cpu", weights_only=False)
    else:
        ref_cpu = golden_kv_quant_sparse_flash_attention(
            cpu_data["query"],
            cpu_data["packed_logical_u8"],
            cpu_data["sparse_indices"],
            cpu_data["actual_kv"],
            scale_value=scenario.scale_value,
            sparse_mode=scenario.sparse_mode,
            key_dtype=scenario.key_dtype,
        )

    builder, op_ids = build_backend_graph(
        backend=backend,
        scenario=scenario,
        layers_io=layers_io,
        prune_tiling=(backend == "triton"),
    )
    try:
        t0 = time.monotonic()
        compile_exported(builder)
        compile_s = round(time.monotonic() - t0, 3)

        resolved0 = builder.tiling_table()[op_ids[0]]
        tiling_info = {
            "tilecnt": int(resolved0.tilecnt),
            "inner_block": dict(resolved0.inner_block),
            "tile_geometry": dict(resolved0.tile_geometry),
            "compiled_mix_mode": builder._compiled_mix_mode,
        }

        builder.run(device_id=device_id)
        torch.npu.synchronize()

        check_indices = (
            list(range(num_layers))
            if num_layers <= 4
            else sorted({0, num_layers // 2, num_layers - 1})
        )
        guard = 256
        worst: Optional[SparseAttentionPrecisionReport] = None
        sample_layer0: Optional[torch.Tensor] = None
        q_dtype = QUERY_DTYPES[scenario.query_dtype]
        for idx in check_indices:
            io = layers_io[idx]
            backing_cpu = io["out_backing"].detach().cpu()
            guard_ok = bool((backing_cpu[:guard] == 7.0).all() and (backing_cpu[-guard:] == 7.0).all())
            out_cpu = io["out"].detach().cpu()
            if idx == 0:
                sample_layer0 = out_cpu.clone()
            rep = evaluate_sparse_attention_precision(
                out_cpu,
                ref_cpu,
                actual_kv=cpu_data["actual_kv"],
                sparse_count=scenario.sparse_count,
                sparse_mode=scenario.sparse_mode,
                q_seq=scenario.q_seq,
                query_dtype=q_dtype,
                guard_ok=guard_ok,
            )
            if worst is None or not rep.passed or rep.max_abs > worst.max_abs:
                worst = rep
                if not rep.passed:
                    break

        assert worst is not None
        for _ in range(warmup):
            builder.run(device_id=device_id)
        torch.npu.synchronize()

        times_ms: list[float] = []
        for _ in range(iters):
            s_ev = torch.npu.Event(enable_timing=True)
            e_ev = torch.npu.Event(enable_timing=True)
            s_ev.record()
            builder.run(device_id=device_id)
            e_ev.record()
            torch.npu.synchronize()
            times_ms.append(float(s_ev.elapsed_time(e_ev)))

        perf = _summarize_timings(times_ms, scenario=scenario, num_layers=num_layers)
    finally:
        builder.finalize()

    return {
        "backend": backend,
        "num_layers": num_layers,
        "compile_seconds": compile_s,
        "tiling": tiling_info,
        "passed": worst.passed,
        "precision": {
            **asdict(worst),
            "checked_layers": check_indices,
        },
        "performance": perf,
        "sample_layer0": sample_layer0,
    }


def _compact_backend(res: dict[str, Any]) -> dict[str, Any]:
    out = dict(res)
    out.pop("sample_layer0", None)
    return out


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    env_cases = (os.environ.get("SFA_GLM52_SUITE_CASES") or "").strip() or "all"
    env_backend = (os.environ.get("SFA_GLM52_BACKEND") or "").strip() or "both"
    env_scratch = (os.environ.get("SFA_GLM52_TRITON_SCRATCH_MODE") or "").strip() or "shared"
    env_warmup = int(os.environ.get("SFA_GLM52_WARMUP") or "8")
    env_iters = int(os.environ.get("SFA_GLM52_ITERS") or "15")
    parser = argparse.ArgumentParser(
        description="GLM 5.2 kv_quant_sparse_flash_attention precision & perf suite.",
    )
    parser.add_argument("--backend", choices=("ascendc", "triton", "both"), default=env_backend)
    parser.add_argument("--case", type=str, default=env_cases, help="Run named case(s) comma-separated, or 'all'.")
    parser.add_argument(
        "--device-id", type=int, default=int(os.environ.get("DEVICE_ID", "0")),
    )
    parser.add_argument("--warmup", type=int, default=env_warmup)
    parser.add_argument("--iters", type=int, default=env_iters)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--triton-scratch-mode",
        choices=("per_layer", "shared"),
        default=env_scratch,
        help="Scratch allocation policy for Triton workspace ports (use shared for large multi-layer tests once scratchless TLA is active).",
    )
    parser.add_argument("--output-json", "--report", dest="output_json", type=Path, default=None)
    parser.add_argument("--worker-pt", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--golden-pt", type=Path, default=None, help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def _scenario_for_name(case_name: str) -> Glm52SparseAttentionScenario:
    for sc in GLM52_SCENARIOS:
        if sc.name == case_name:
            return sc
    raise ValueError(f"unknown case {case_name!r}")


def _run_worker(args: argparse.Namespace) -> int:
    os.environ["TRITON_MEGAKERNEL"] = "1"
    if args.backend == "triton" and os.environ.get("TRITON_DISABLE_FFTS") is None:
        os.environ["TRITON_DISABLE_FFTS"] = "1"
    torch.npu.set_device(args.device_id)
    torch.manual_seed(args.seed)

    scenario = _scenario_for_name(args.case)
    try:
        res = run_backend_benchmark(
            backend=args.backend,
            scenario=scenario,
            device_id=args.device_id,
            warmup=args.warmup,
            iters=args.iters,
            seed=args.seed,
            triton_scratch_mode=args.triton_scratch_mode,
            golden_path=args.golden_pt,
        )
    except Exception as exc:
        tb = traceback.format_exc()
        print(f"[ERROR] case={args.case} backend={args.backend} failed:\n{tb}", flush=True)
        res = {"backend": args.backend, "passed": False, "error": f"{type(exc).__name__}: {exc}\n{tb}"}

    if args.worker_pt is not None:
        torch.save(res, args.worker_pt)
    return 0 if res.get("passed", False) else 1


def _invoke_subprocess_worker(
    *,
    case_name: str,
    backend: str,
    args: argparse.Namespace,
    worker_pt: Path,
    golden_pt: Path,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-u",
        os.path.abspath(__file__),
        "--case",
        case_name,
        "--backend",
        backend,
        "--device-id",
        str(args.device_id),
        "--warmup",
        str(args.warmup),
        "--iters",
        str(args.iters),
        "--seed",
        str(args.seed),
        "--triton-scratch-mode",
        str(args.triton_scratch_mode),
        "--worker-pt",
        str(worker_pt),
        "--golden-pt",
        str(golden_pt),
    ]
    done = subprocess.run(cmd, timeout=600)
    if worker_pt.is_file():
        return torch.load(worker_pt, map_location="cpu", weights_only=False)
    return {
        "backend": backend,
        "passed": False,
        "error": f"worker exited {done.returncode} without writing result payload",
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.worker_pt is not None:
        return _run_worker(args)

    selected_backends = BACKENDS if args.backend == "both" else (args.backend,)
    if args.case is None or args.case == "all":
        selected_scenarios = list(GLM52_SCENARIOS)
    else:
        wanted = {part.strip() for part in args.case.split(",") if part.strip()}
        selected_scenarios = [sc for sc in GLM52_SCENARIOS if sc.name in wanted]
        if len(selected_scenarios) != len(wanted):
            known = {sc.name for sc in GLM52_SCENARIOS}
            raise ValueError(f"unknown case(s): {sorted(wanted - known)}")

    cases_out: list[dict[str, Any]] = []
    all_passed = True

    with tempfile.TemporaryDirectory(prefix="sfa_glm52_suite_") as tmpdir:
        for scenario in selected_scenarios:
            name = scenario.name
            print(
                f"[CASE] {name}: L={scenario.layers}, B={scenario.batch}, S1={scenario.q_seq}, "
                f"H={scenario.heads}, KV={scenario.kv_capacity}, TopK={scenario.sparse_count}, "
                f"layout={scenario.layout_kv}(bs={scenario.block_size}), mode={scenario.sparse_mode}, "
                f"q={scenario.query_dtype}, k={scenario.key_dtype}",
                flush=True,
            )
            cpu_data = build_cpu_case(scenario, seed=args.seed)
            ref_cpu = golden_kv_quant_sparse_flash_attention(
                cpu_data["query"],
                cpu_data["packed_logical_u8"],
                cpu_data["sparse_indices"],
                cpu_data["actual_kv"],
                scale_value=scenario.scale_value,
                sparse_mode=scenario.sparse_mode,
                key_dtype=scenario.key_dtype,
            )
            golden_pt = Path(tmpdir) / f"{name}_golden.pt"
            torch.save(ref_cpu, golden_pt)

            case_results: dict[str, dict[str, Any]] = {}
            case_errors: dict[str, str] = {}
            for backend in selected_backends:
                worker_pt = Path(tmpdir) / f"{name}_{backend}.pt"
                res = _invoke_subprocess_worker(
                    case_name=name,
                    backend=backend,
                    args=args,
                    worker_pt=worker_pt,
                    golden_pt=golden_pt,
                )
                if "error" in res:
                    case_errors[backend] = str(res["error"])
                    all_passed = False
                else:
                    case_results[backend] = res
                    all_passed = all_passed and bool(res["passed"])

            pairwise: Optional[dict[str, Any]] = None
            speedup_mean: Optional[float] = None
            speedup_median: Optional[float] = None
            if "ascendc" in case_results and "triton" in case_results:
                a_mean = case_results["ascendc"]["performance"]["mean_us"]
                t_mean = case_results["triton"]["performance"]["mean_us"]
                a_med = case_results["ascendc"]["performance"]["median_us"]
                t_med = case_results["triton"]["performance"]["median_us"]
                speedup_mean = round(a_mean / t_mean, 4) if t_mean > 0 else None
                speedup_median = round(a_med / t_med, 4) if t_med > 0 else None
                a0 = case_results["ascendc"].get("sample_layer0")
                t0 = case_results["triton"].get("sample_layer0")
                if a0 is not None and t0 is not None:
                    pair = evaluate_sparse_attention_precision(
                        t0,
                        a0,
                        actual_kv=cpu_data["actual_kv"],
                        sparse_count=scenario.sparse_count,
                        sparse_mode=scenario.sparse_mode,
                        q_seq=scenario.q_seq,
                        query_dtype=QUERY_DTYPES[scenario.query_dtype],
                    )
                    pairwise = asdict(pair)
                print(
                    f"  ascendc={a_mean:.2f} us (med={a_med:.2f}, {case_results['ascendc']['performance']['per_layer_us']:.2f} us/L, "
                    f"ok={case_results['ascendc']['passed']}, max_abs={case_results['ascendc']['precision']['max_abs']}) | "
                    f"triton={t_mean:.2f} us (med={t_med:.2f}, {case_results['triton']['performance']['per_layer_us']:.2f} us/L, "
                    f"ok={case_results['triton']['passed']}, max_abs={case_results['triton']['precision']['max_abs']}) | "
                    f"speedup(AscendC/TD)={speedup_mean}x (med={speedup_median}x) | "
                    f"pair_rel_l2={pairwise['rel_l2'] if pairwise else None}",
                    flush=True,
                )

            entry: dict[str, Any] = {
                "name": name,
                "scenario": asdict(scenario),
                "passed": (
                    all(r["passed"] for r in case_results.values())
                    and not case_errors
                ),
                "speedup_ascendc_over_triton_mean": speedup_mean,
                "speedup_ascendc_over_triton_median": speedup_median,
                "pairwise_triton_vs_ascendc": pairwise,
            }
            for b, r in case_results.items():
                entry[b] = _compact_backend(r)
            for b, err in case_errors.items():
                entry[b] = {"passed": False, "error": err}
            cases_out.append(entry)

    env_report = (os.environ.get("SFA_GLM52_SUITE_OUTPUT_JSON") or "").strip()
    output_json = args.output_json or (Path(env_report) if env_report else DEFAULT_REPORT_PATH)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(
            {
                "device_id": args.device_id,
                "all_passed": all_passed,
                "cases": cases_out,
            },
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"[DONE] wrote {output_json} (all_passed={all_passed})", flush=True)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
