# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Direct-GraphIR RankMixer builder (L4 non-LLM litmus test).

Imports ONLY L0 target, L2 ir, and local config. Zero LLM assumptions
(no positions, KV caches, sequence lengths, or StatePorts) and zero fake executors.
"""
from __future__ import annotations

from ...ir import GraphBuilder, Program, Value
from ...target import DType
from .config import RankMixerConfig


def build_rankmixer_program(cfg: RankMixerConfig, *, batch_size: int) -> Program:
    """Build single-device BF16 RankMixer forward directly in GraphIR.

    All reshapes are zero-copy full-buffer views; ``token_mix`` is the single
    explicit physical reorder operator in the graph.
    """
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError(f"batch_size must be positive int, got {batch_size!r}")
    g = GraphBuilder(entry="rankmixer_eval")
    groups = cfg.num_features
    width = cfg.output_dim
    rows = batch_size * groups

    # Flattened offset feature IDs [B * G] INT32 (zero sequence/position concept).
    indices = g.input("indices", (rows,), DType.INT32)
    embed_w = g.weight("embeddings", (groups * cfg.hash_size, cfg.embedding_dim), DType.BF16)
    (emb_flat,) = g.op("gather_v2", (embed_w, indices), (("embedding_flat", (rows, cfg.embedding_dim), DType.BF16),))
    emb = g.view(emb_flat, shape=(batch_size, groups, cfg.embedding_dim), name="embedding")
    g.record("embedding", emb)

    def _project(x: Value, name: str, out_dim: int, activation: str) -> Value:
        shape = x.type.concrete_shape()
        if len(shape) == 3:
            k = shape[2]
            k_pad = ((k + 15) // 16) * 16
            w = g.weight(f"{name}.weight", (groups, out_dim, k_pad), DType.BF16)
            (prod,) = g.op("grouped_linear", (x, w), ((f"{name}.prod", (batch_size, groups, out_dim), DType.BF16),))
            bias = g.weight(f"{name}.bias", (groups, out_dim), DType.BF16)
            out_shape: tuple[int, ...] = (batch_size, groups, out_dim)
        else:
            k = shape[1]
            w = g.weight(f"{name}.weight", (out_dim, k), DType.BF16)
            (prod,) = g.op("matmul_colmajor", (x, w), ((f"{name}.prod", (batch_size, out_dim), DType.BF16),))
            bias = g.weight(f"{name}.bias", (out_dim,), DType.BF16)
            out_shape = (batch_size, out_dim)
        (res,) = g.op(
            "bias_activation",
            (prod, bias),
            ((f"{name}.out", out_shape, DType.BF16),),
            attrs={"activation": activation},
        )
        return res

    x = _project(emb, "token", width, "none")
    g.record("token", x)

    norm_gamma = norm_beta = None
    if cfg.use_add_norm and width > 128:
        norm_gamma = g.weight("norm.identity_gamma", (width,), DType.BF16)
        norm_beta = g.weight("norm.identity_beta", (width,), DType.BF16)

    for i in range(cfg.num_layers):
        pfx = f"layers.{i}"
        (mixed,) = g.op(
            "token_mix",
            (x,),
            ((f"{pfx}.mix", (batch_size, groups, width), DType.BF16),),
            attrs={"heads": cfg.heads},
        )
        g.record(f"{pfx}.mix", mixed)

        if cfg.use_add_norm:
            m_2d = g.view(mixed, shape=(batch_size, groups * width), name=f"{pfx}.mix_2d")
            x_2d = g.view(x, shape=(batch_size, groups * width), name=f"{pfx}.x_2d")
            residual_2d = g.add(m_2d, x_2d, name=f"{pfx}.residual_2d")
            if width <= 128:
                res_3d = g.view(residual_2d, shape=(batch_size, groups, width), name=f"{pfx}.res_3d")
                (norm_3d,) = g.op(
                    "layer_norm_inference",
                    (res_3d,),
                    ((f"{pfx}.norm", (batch_size, groups, width), DType.BF16),),
                    attrs={"epsilon": 1e-5},
                )
                mixed = norm_3d
            else:
                assert norm_gamma is not None and norm_beta is not None
                res_rows = g.view(residual_2d, shape=(rows, width), name=f"{pfx}.res_rows")
                norm_rows, _mean, _rstd = g.op(
                    "layer_norm_v4",
                    (res_rows, norm_gamma, norm_beta),
                    (
                        (f"{pfx}.norm_rows", (rows, width), DType.BF16),
                        (f"{pfx}.norm_mean", (rows, 1), DType.FP32),
                        (f"{pfx}.norm_rstd", (rows, 1), DType.FP32),
                    ),
                    attrs={"epsilon": 1e-5, "normalized_shape": width},
                )
                mixed = g.view(norm_rows, shape=(batch_size, groups, width), name=f"{pfx}.norm")
            g.record(f"{pfx}.norm", mixed)

        hidden = _project(mixed, f"{pfx}.fc1", cfg.hidden_dim, "gelu")
        g.record(f"{pfx}.fc1", hidden)
        x = _project(hidden, f"{pfx}.fc2", width, "none")
        g.record(f"{pfx}.fc2", x)

    x_head = g.view(x, shape=(batch_size, groups * width), name="head.input")
    for i, dim in enumerate(cfg.mix_hidden_dims):
        x_head = _project(x_head, f"head.{i}", dim, "relu")
        g.record(f"head.{i}", x_head)

    logits_2d = _project(x_head, f"head.{len(cfg.mix_hidden_dims)}", 1, "none")
    (probs_2d,) = g.op("sigmoid", (logits_2d,), (("probs_2d", (batch_size, 1), DType.BF16),))
    logits = g.view(logits_2d, shape=(batch_size,), name="logits")
    probs = g.view(probs_2d, shape=(batch_size,), name="probs")
    g.output("logits", logits)
    g.output("probs", probs)
    return g.finish()
