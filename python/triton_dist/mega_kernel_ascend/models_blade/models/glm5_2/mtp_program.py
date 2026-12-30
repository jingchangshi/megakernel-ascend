# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Direct-GraphIR GLM 5.2 MTP builders: hidden_only, recurrent, and fused_extend (no generic loop dialect)."""
from __future__ import annotations

from ...ir import GraphBuilder, Program, Value
from ...target import DType
from .target_program import Glm52Config, _promote_capture_boundaries, _weight, emit_glm52_decoder_layer


def _emit_mtp_step_body(
    g: GraphBuilder,
    cfg: Glm52Config,
    *,
    step: int,
    tokens: int,
    batch_size: int,
    num_blocks: int,
    block_size: int,
    input_ids: Value,
    positions: Value,
    prev_hidden: Value,
    q_seq_len: Value,
    kv_seq_len: Value,
    block_tables: Value,
    slot_mapping: Value,
    mla_sin: Value,
    mla_cos: Value,
    index_cos_sin: Value,
    embed_w: Value,
    wcache: dict[str, Value],
    prev_topk: Value | None,
    force_reuse_topk: bool,
    mask_position_zero: bool = True,
    capture_boundaries: bool = False,
) -> tuple[Value, Value, Value | None]:
    """Emit one NextN MTP step (embed -> optional pos==0 mask -> enorm/hnorm/concat/eh_proj -> layer -> shared norm)."""
    mtp_layer_id = cfg.effective_mtp_layer_start + (step % cfg.num_nextn_predict_layers)
    root = f"model.layers.{mtp_layer_id}"
    tap = f"mtp.step{step}"
    h = cfg.hidden_size

    (tok_h,) = g.op("gather_v2", (embed_w, input_ids), ((f"{tap}.embed", (tokens, h), DType.BF16),))

    if mask_position_zero:
        # Match baseline modules/glm5_2_mtp.py:100-108: zero out embedding rows where position == 0.
        (pos_zero_i8,) = g.op(
            "equal_scalar_1d",
            (positions,),
            ((f"{tap}.pos_zero_i8", (tokens,), DType.INT8),),
            attrs={"scalar_value": 0},
        )
        pos_zero_u8 = g.view(pos_zero_i8, dtype=DType.UINT8, name=f"{tap}.pos_zero_u8")
        (zero_h,) = g.op("zeros_like", (tok_h,), ((f"{tap}.zero_embed", (tokens, h), DType.BF16),))
        (tok_h,) = g.op(
            "select_v2",
            (pos_zero_u8, zero_h, tok_h),
            ((f"{tap}.masked_embed", (tokens, h), DType.BF16),),
        )

    enorm_w = _weight(g, wcache, f"{root}.enorm.weight", (h,), DType.BF16)
    hnorm_w = _weight(g, wcache, f"{root}.hnorm.weight", (h,), DType.BF16)
    (tok_n,) = g.op("rms_norm", (tok_h, enorm_w), ((f"{tap}.enorm", (tokens, h), DType.BF16),), attrs={"rms_eps": cfg.rms_norm_eps})
    (hid_n,) = g.op("rms_norm", (prev_hidden, hnorm_w), ((f"{tap}.hnorm", (tokens, h), DType.BF16),), attrs={"rms_eps": cfg.rms_norm_eps})
    (combined,) = g.op("concat_d", (tok_n, hid_n), ((f"{tap}.concat", (tokens, 2 * h), DType.BF16),))

    eh_w = _weight(g, wcache, f"{root}.eh_proj.weight", (h, 2 * h), DType.BF16)
    (eh_out,) = g.op("matmul_colmajor", (combined, eh_w), ((f"{tap}.eh_proj", (tokens, h), DType.BF16),))

    attn_boundaries: dict[str, Value] | None = {} if capture_boundaries else None
    layer_out, layer_res, topk = emit_glm52_decoder_layer(
        g,
        cfg,
        layer_id=mtp_layer_id,
        tokens=tokens,
        num_blocks=num_blocks,
        block_size=block_size,
        hidden=eh_out,
        residual=None,
        q_seq_len=q_seq_len,
        kv_seq_len=kv_seq_len,
        block_tables=block_tables,
        slot_mapping=slot_mapping,
        mla_sin=mla_sin,
        mla_cos=mla_cos,
        index_positions=positions,
        index_cos_sin=index_cos_sin,
        kv_state_name=f"mtp.layer.{mtp_layer_id}.kv_cache",
        idx_k_state_name=f"mtp.layer.{mtp_layer_id}.index_k_cache",
        idx_scale_state_name=f"mtp.layer.{mtp_layer_id}.index_k_scale",
        prev_topk=prev_topk,
        run_attention=True,
        force_reuse_topk=force_reuse_topk,
        weight_prefix=root,
        tap_prefix=tap,
        wcache=wcache,
        batch_size=batch_size,
        attn_boundary_out=attn_boundaries,
        capture_boundaries=capture_boundaries,
    )
    if attn_boundaries is not None:
        for bname, bval in attn_boundaries.items():
            g.output(f"mtp_attention.step_{step}.{bname}", bval)
    if capture_boundaries:
        # Mirror this step's recorded semantic boundaries under the layer's canonical name
        # (matching BlockRT's last-invocation layer dump convention for Golden --scope boundaries).
        tap_dot = f"{tap}."
        for dname, dval in g.diagnostic_items():
            if dname.startswith(tap_dot):
                g.record(f"{root}.{dname[len(tap_dot):]}", dval)
    summed = g.add(layer_out, layer_res, name=f"{tap}.summed")
    sh_norm_w = _weight(g, wcache, f"{root}.shared_head.norm.weight", (h,), DType.BF16)
    (recycle,) = g.op(
        "rms_norm",
        (summed, sh_norm_w),
        ((f"{tap}.recycle", (tokens, h), DType.BF16),),
        attrs={"rms_eps": cfg.rms_norm_eps},
    )
    return summed, recycle, topk


def mtp_accessed_layer_ids(cfg: Glm52Config, num_spec_steps: int) -> tuple[int, ...]:
    """Return ordered unique NextN layer indices accessed across ``num_spec_steps``."""
    return tuple(
        dict.fromkeys(
            cfg.effective_mtp_layer_start + (s % cfg.num_nextn_predict_layers)
            for s in range(max(1, int(num_spec_steps)))
        )
    )


def _declare_mtp_states(
    g: GraphBuilder,
    cfg: Glm52Config,
    *,
    num_blocks: int,
    block_size: int,
    num_spec_steps: int = 1,
) -> None:
    for lid in mtp_accessed_layer_ids(cfg, num_spec_steps):
        g.state(f"mtp.layer.{lid}.kv_cache", (num_blocks, block_size, 1, cfg.kv_record_bytes), DType.FP8_E4M3)
        g.state(f"mtp.layer.{lid}.index_k_cache", (num_blocks * block_size, cfg.index_head_dim), DType.FP8_E4M3)
        g.state(f"mtp.layer.{lid}.index_k_scale", (num_blocks * block_size, 1), DType.FP32)


def _emit_mtp_logits_and_sample(
    g: GraphBuilder,
    cfg: Glm52Config,
    wcache: dict[str, Value],
    *,
    step: int,
    rows: int,
    norm_hidden: Value,
) -> tuple[Value, Value]:
    mtp_layer_id = cfg.effective_mtp_layer_start + (step % cfg.num_nextn_predict_layers)
    root = f"model.layers.{mtp_layer_id}"
    local_vocab = cfg.vocab_size // cfg.tp_size
    head_w = _weight(g, wcache, f"{root}.shared_head.head.weight", (local_vocab, cfg.hidden_size), DType.BF16)
    (logits,) = g.op("matmul_lmhead", (norm_hidden, head_w), ((f"mtp.step{step}.logits_local", (rows, local_vocab), DType.BF16),))
    if cfg.tp_size > 1 and not cfg.disable_communication:
        (logits,) = g.op(
            "all_gather",
            (logits,),
            ((f"mtp.step{step}.logits", (rows, cfg.vocab_size), DType.BF16),),
            attrs={"world_size": cfg.tp_size, "rank": cfg.tp_rank},
        )
    (token,) = g.op("arg_max_v2", (logits,), ((f"mtp.step{step}.token", (rows,), DType.INT32),))
    return logits, token


def mtp_hidden_only_entry_name(
    cfg: Glm52Config,
    *,
    tokens: int,
    num_blocks: int,
    block_size: int = 128,
    max_blocks: int | None = None,
    batch_size: int = 1,
    index_rope_table_len: int | None = None,
    capture_boundaries: bool = False,
) -> str:
    eff_max_blocks = num_blocks if max_blocks is None else int(max_blocks)
    eff_rope_len = cfg.max_position_embeddings if index_rope_table_len is None else int(index_rope_table_len)
    cb = "_cb1" if capture_boundaries else ""
    return (
        f"glm52_mtp_hidden_only_b{batch_size}_t{tokens}_nb{num_blocks}"
        f"_mb{eff_max_blocks}_bs{block_size}_p{eff_rope_len}_ls{cfg.effective_mtp_layer_start}{cb}"
    )


def mtp_recurrent_entry_name(
    cfg: Glm52Config,
    *,
    batch_size: int,
    num_spec_steps: int,
    num_blocks: int,
    block_size: int = 128,
    max_blocks: int | None = None,
    index_rope_table_len: int | None = None,
    return_step_logits: bool = False,
    capture_boundaries: bool = False,
) -> str:
    eff_max_blocks = num_blocks if max_blocks is None else int(max_blocks)
    eff_rope_len = cfg.max_position_embeddings if index_rope_table_len is None else int(index_rope_table_len)
    cb = "_cb1" if capture_boundaries else ""
    return (
        f"glm52_mtp_recurrent_b{batch_size}_s{num_spec_steps}_nb{num_blocks}"
        f"_mb{eff_max_blocks}_bs{block_size}_p{eff_rope_len}_logits{int(return_step_logits)}"
        f"_ls{cfg.effective_mtp_layer_start}{cb}"
    )


def mtp_fused_extend_entry_name(
    cfg: Glm52Config,
    *,
    num_spec_steps: int,
    num_blocks: int,
    block_size: int = 128,
    max_blocks: int | None = None,
    index_rope_table_len: int | None = None,
    return_step_logits: bool = False,
    capture_boundaries: bool = False,
) -> str:
    eff_max_blocks = num_blocks if max_blocks is None else int(max_blocks)
    eff_rope_len = cfg.max_position_embeddings if index_rope_table_len is None else int(index_rope_table_len)
    cb = "_cb1" if capture_boundaries else ""
    return (
        f"glm52_mtp_fused_extend_s{num_spec_steps}_nb{num_blocks}"
        f"_mb{eff_max_blocks}_bs{block_size}_p{eff_rope_len}_logits{int(return_step_logits)}"
        f"_ls{cfg.effective_mtp_layer_start}{cb}"
    )


def build_glm52_mtp_hidden_only_program(
    cfg: Glm52Config,
    *,
    tokens: int,
    num_blocks: int,
    block_size: int = 128,
    max_blocks: int | None = None,
    batch_size: int = 1,
    index_rope_table_len: int | None = None,
    capture_boundaries: bool = False,
    entry: str | None = None,
) -> Program:
    """Form 1: SGLang 1-step hidden-only MTP — preserves ALL input rows with pos==0 masking (no sampling)."""
    if cfg.num_nextn_predict_layers <= 0:
        raise ValueError("num_nextn_predict_layers must be positive")
    eff_max_blocks = num_blocks if max_blocks is None else int(max_blocks)
    eff_rope_len = cfg.max_position_embeddings if index_rope_table_len is None else int(index_rope_table_len)
    if tokens <= 0 or batch_size <= 0 or tokens % batch_size != 0 or eff_max_blocks <= 0 or eff_rope_len <= 0:
        raise ValueError("invalid hidden_only MTP bucket dimensions")
    entry_name = entry or mtp_hidden_only_entry_name(
        cfg,
        tokens=tokens,
        num_blocks=num_blocks,
        block_size=block_size,
        max_blocks=eff_max_blocks,
        batch_size=batch_size,
        index_rope_table_len=eff_rope_len,
        capture_boundaries=capture_boundaries,
    )
    g = GraphBuilder(entry=entry_name)
    _declare_mtp_states(g, cfg, num_blocks=num_blocks, block_size=block_size, num_spec_steps=1)

    input_ids = g.input("input_ids", (tokens,), DType.INT32)
    positions = g.input("positions", (tokens,), DType.INT64)
    prev_hidden = g.input("previous_hidden_states", (tokens, cfg.hidden_size), DType.BF16)
    q_seq_len = g.input("q_seq_len", (batch_size,), DType.INT32)
    kv_seq_len = g.input("kv_seq_len", (batch_size,), DType.INT32)
    block_tables = g.input("block_tables", (batch_size, eff_max_blocks), DType.INT32)
    slot_mapping = g.input("slot_mapping", (tokens, 1), DType.INT64)
    mla_sin = g.input("mla_sin_cache", (tokens, cfg.qk_rope_head_dim), DType.BF16)
    mla_cos = g.input("mla_cos_cache", (tokens, cfg.qk_rope_head_dim), DType.BF16)
    idx_cs = g.input("index_cos_sin_cache", (eff_rope_len, 64), DType.BF16)
    embed_w = g.weight("model.embed_tokens.weight", (cfg.vocab_size, cfg.hidden_size), DType.BF16)
    wcache: dict[str, Value] = {"model.embed_tokens.weight": embed_w}

    _, recycle, topk = _emit_mtp_step_body(
        g,
        cfg,
        step=0,
        tokens=tokens,
        batch_size=batch_size,
        num_blocks=num_blocks,
        block_size=block_size,
        input_ids=input_ids,
        positions=positions,
        prev_hidden=prev_hidden,
        q_seq_len=q_seq_len,
        kv_seq_len=kv_seq_len,
        block_tables=block_tables,
        slot_mapping=slot_mapping,
        mla_sin=mla_sin,
        mla_cos=mla_cos,
        index_cos_sin=idx_cs,
        embed_w=embed_w,
        wcache=wcache,
        prev_topk=None,
        force_reuse_topk=False,
        mask_position_zero=True,
        capture_boundaries=capture_boundaries,
    )
    # Match baseline modules/glm5_2_mtp.py:220-235: return every input row; caller owns sampling.
    g.output("final_hidden_states", recycle)
    g.output("final_positions", positions)
    if topk is not None:
        g.output("first_topk_indices", topk)
    if capture_boundaries:
        _promote_capture_boundaries(g)
    return g.finish()


def build_glm52_mtp_recurrent_program(
    cfg: Glm52Config,
    *,
    batch_size: int,
    num_spec_steps: int,
    num_blocks: int,
    block_size: int = 128,
    max_blocks: int | None = None,
    index_rope_table_len: int | None = None,
    return_step_logits: bool = False,
    capture_boundaries: bool = False,
    entry: str | None = None,
) -> Program:
    """Form 2: Fixed-step unrolled recurrent greedy MTP preserving per-request batch identity (B=batch_size, S1=1)."""
    if num_spec_steps <= 1:
        raise ValueError("recurrent MTP requires num_spec_steps > 1")
    eff_max_blocks = num_blocks if max_blocks is None else int(max_blocks)
    eff_rope_len = cfg.max_position_embeddings if index_rope_table_len is None else int(index_rope_table_len)
    if batch_size <= 0 or eff_max_blocks <= 0 or eff_rope_len <= 0:
        raise ValueError("invalid recurrent MTP bucket dimensions")
    entry_name = entry or mtp_recurrent_entry_name(
        cfg,
        batch_size=batch_size,
        num_spec_steps=num_spec_steps,
        num_blocks=num_blocks,
        block_size=block_size,
        max_blocks=eff_max_blocks,
        index_rope_table_len=eff_rope_len,
        return_step_logits=return_step_logits,
        capture_boundaries=capture_boundaries,
    )
    g = GraphBuilder(entry=entry_name)
    _declare_mtp_states(g, cfg, num_blocks=num_blocks, block_size=block_size, num_spec_steps=num_spec_steps)
    g.state("draft_token_ids", (num_spec_steps, batch_size), DType.INT32)

    cur_ids = g.input("input_ids", (batch_size,), DType.INT32)
    cur_hidden = g.input("target_hidden_states", (batch_size, cfg.hidden_size), DType.BF16)
    sample_idx = g.input("token_indices_to_sample", (batch_size,), DType.INT64)
    idx_cs = g.input("index_cos_sin_cache", (eff_rope_len, 64), DType.BF16)
    embed_w = g.weight("model.embed_tokens.weight", (cfg.vocab_size, cfg.hidden_size), DType.BF16)
    wcache: dict[str, Value] = {"model.embed_tokens.weight": embed_w}

    first_topk: Value | None = None
    cur_pos: Value | None = None
    for step in range(num_spec_steps):
        p = f"step.{step}"
        cur_pos = g.input(f"{p}.positions", (batch_size,), DType.INT64)
        q_len = g.input(f"{p}.q_seq_len", (batch_size,), DType.INT32)
        kv_len = g.input(f"{p}.kv_seq_len", (batch_size,), DType.INT32)
        bt = g.input(f"{p}.block_tables", (batch_size, eff_max_blocks), DType.INT32)
        sm = g.input(f"{p}.slot_mapping", (batch_size, 1), DType.INT64)
        sin_c = g.input(f"{p}.mla_sin_cache", (batch_size, cfg.qk_rope_head_dim), DType.BF16)
        cos_c = g.input(f"{p}.mla_cos_cache", (batch_size, cfg.qk_rope_head_dim), DType.BF16)

        _, recycle, topk = _emit_mtp_step_body(
            g,
            cfg,
            step=step,
            tokens=batch_size,
            batch_size=batch_size,
            num_blocks=num_blocks,
            block_size=block_size,
            input_ids=cur_ids,
            positions=cur_pos,
            prev_hidden=cur_hidden,
            q_seq_len=q_len,
            kv_seq_len=kv_len,
            block_tables=bt,
            slot_mapping=sm,
            mla_sin=sin_c,
            mla_cos=cos_c,
            index_cos_sin=idx_cs,
            embed_w=embed_w,
            wcache=wcache,
            prev_topk=first_topk if cfg.index_share_for_mtp_iteration else None,
            force_reuse_topk=(step > 0 and cfg.index_share_for_mtp_iteration),
            mask_position_zero=(step == 0),
            capture_boundaries=capture_boundaries,
        )
        logits, token = _emit_mtp_logits_and_sample(g, cfg, wcache, step=step, rows=batch_size, norm_hidden=recycle)
        if return_step_logits:
            g.output(f"step_{step}_logits", logits)
        # Kernel reads scalar row index from args[0]; ios = [data, updates, output].
        tok_row = g.view(token, shape=(1, batch_size), name=f"step_{step}_tok_row")
        g.op(
            "scatter_update_scalar",
            (g.state_current("draft_token_ids"), tok_row),
            (),
            attrs={"step": step},
            state_updates=("draft_token_ids",),
        )
        if step == 0 and topk is not None:
            # kernels/index_3d.py expects 4 IO slots: [x[D0,D1,N], idx0[M], idx1[M], y[M,N]].
            sample_idx_2d = g.view(sample_idx, shape=(batch_size, 1), name=f"{p}.sample_idx_2d")
            (zero_idx1_2d,) = g.op("zeros_like", (sample_idx_2d,), ((f"{p}.zero_idx1_2d", (batch_size, 1), DType.INT64),))
            zero_idx1 = g.view(zero_idx1_2d, shape=(batch_size,), name=f"{p}.zero_idx1")
            (sel_topk_2d,) = g.op(
                "index_3d",
                (topk, sample_idx, zero_idx1),
                ((f"{p}.sel_topk_2d", (batch_size, cfg.index_topk), DType.INT32),),
            )
            sel_topk = g.view(sel_topk_2d, shape=(batch_size, 1, cfg.index_topk), name="first_topk_indices")
            first_topk = sel_topk
            g.output("first_topk_indices", first_topk)
        cur_hidden = recycle
        cur_ids = token

    assert cur_pos is not None
    g.output("final_hidden_states", cur_hidden)
    g.output("final_positions", cur_pos)
    if capture_boundaries:
        _promote_capture_boundaries(g)
    return g.finish()


def build_glm52_mtp_fused_extend_program(
    cfg: Glm52Config,
    *,
    num_spec_steps: int,
    num_blocks: int,
    block_size: int = 128,
    max_blocks: int | None = None,
    index_rope_table_len: int | None = None,
    return_step_logits: bool = False,
    capture_boundaries: bool = False,
    entry: str | None = None,
) -> Program:
    """Form 3: Fixed-width BS=1 fused extend (step 0 has N+1 tokens, steps 1..N-1 decode 1 token)."""
    if num_spec_steps <= 1:
        raise ValueError("fused_extend MTP requires num_spec_steps > 1")
    if cfg.num_nextn_predict_layers != 1:
        raise ValueError("fused_extend MTP requires num_nextn_predict_layers == 1")
    if num_spec_steps > 2 and not cfg.index_share_for_mtp_iteration:
        raise ValueError("fused_extend MTP with num_spec_steps > 2 requires index_share_for_mtp_iteration=True")
    eff_max_blocks = num_blocks if max_blocks is None else int(max_blocks)
    eff_rope_len = cfg.max_position_embeddings if index_rope_table_len is None else int(index_rope_table_len)
    if eff_max_blocks <= 0 or eff_rope_len <= 0:
        raise ValueError("invalid fused_extend MTP bucket dimensions")
    extend_tokens = num_spec_steps + 1
    entry_name = entry or mtp_fused_extend_entry_name(
        cfg,
        num_spec_steps=num_spec_steps,
        num_blocks=num_blocks,
        block_size=block_size,
        max_blocks=eff_max_blocks,
        index_rope_table_len=eff_rope_len,
        return_step_logits=return_step_logits,
        capture_boundaries=capture_boundaries,
    )
    g = GraphBuilder(entry=entry_name)
    _declare_mtp_states(g, cfg, num_blocks=num_blocks, block_size=block_size, num_spec_steps=num_spec_steps)
    g.state("draft_token_ids", (num_spec_steps, 1), DType.INT32)

    cur_ids = g.input("input_ids", (extend_tokens,), DType.INT32)
    cur_hidden = g.input("target_hidden_states", (extend_tokens, cfg.hidden_size), DType.BF16)
    first_sample_idx = g.input("token_indices_to_sample", (1,), DType.INT64)
    later_sample_idx = g.input("later_sample_indices", (1,), DType.INT64)
    idx_cs = g.input("index_cos_sin_cache", (eff_rope_len, 64), DType.BF16)
    embed_w = g.weight("model.embed_tokens.weight", (cfg.vocab_size, cfg.hidden_size), DType.BF16)
    wcache: dict[str, Value] = {"model.embed_tokens.weight": embed_w}

    recurrent_topk: Value | None = None
    cur_pos: Value | None = None
    for step in range(num_spec_steps):
        p = f"step.{step}"
        tok = extend_tokens if step == 0 else 1
        cur_pos = g.input(f"{p}.positions", (tok,), DType.INT64)
        q_len = g.input(f"{p}.q_seq_len", (1,), DType.INT32)
        kv_len = g.input(f"{p}.kv_seq_len", (1,), DType.INT32)
        bt = g.input(f"{p}.block_tables", (1, eff_max_blocks), DType.INT32)
        sm = g.input(f"{p}.slot_mapping", (tok, 1), DType.INT64)
        sin_c = g.input(f"{p}.mla_sin_cache", (tok, cfg.qk_rope_head_dim), DType.BF16)
        cos_c = g.input(f"{p}.mla_cos_cache", (tok, cfg.qk_rope_head_dim), DType.BF16)

        _, hidden_out, topk = _emit_mtp_step_body(
            g,
            cfg,
            step=step,
            tokens=tok,
            batch_size=1,
            num_blocks=num_blocks,
            block_size=block_size,
            input_ids=cur_ids,
            positions=cur_pos,
            prev_hidden=cur_hidden,
            q_seq_len=q_len,
            kv_seq_len=kv_len,
            block_tables=bt,
            slot_mapping=sm,
            mla_sin=sin_c,
            mla_cos=cos_c,
            index_cos_sin=idx_cs,
            embed_w=embed_w,
            wcache=wcache,
            prev_topk=recurrent_topk,
            force_reuse_topk=(step > 1),
            mask_position_zero=(step == 0),
            capture_boundaries=capture_boundaries,
        )
        if step < 2:
            assert topk is not None
            sel_idx = first_sample_idx if step == 0 else later_sample_idx
            sel_idx_2d = g.view(sel_idx, shape=(1, 1), name=f"{p}.sel_idx_2d")
            (zero_idx1_2d,) = g.op("zeros_like", (sel_idx_2d,), ((f"{p}.zero_idx1_2d", (1, 1), DType.INT64),))
            zero_idx1 = g.view(zero_idx1_2d, shape=(1,), name=f"{p}.zero_idx1")
            (sel_topk_2d,) = g.op(
                "index_3d",
                (topk, sel_idx, zero_idx1),
                ((f"{p}.sel_topk_2d", (1, cfg.index_topk), DType.INT32),),
            )
            sel_topk = g.view(sel_topk_2d, shape=(1, 1, cfg.index_topk), name=f"{p}.sel_topk")
            if step == 0:
                (hidden_out,) = g.op(
                    "index_rows", (hidden_out, sel_idx), (("first_hidden_states", (1, cfg.hidden_size), DType.BF16),)
                )
                g.output("first_hidden_states", hidden_out)
                g.output("first_topk_indices", sel_topk)
            else:
                recurrent_topk = sel_topk
                g.output("recurrent_topk_indices", recurrent_topk)

        logits, token = _emit_mtp_logits_and_sample(g, cfg, wcache, step=step, rows=1, norm_hidden=hidden_out)
        if return_step_logits:
            g.output(f"step_{step}_logits", logits)
        tok_row = g.view(token, shape=(1, 1), name=f"step_{step}_tok_row")
        g.op(
            "scatter_update_scalar",
            (g.state_current("draft_token_ids"), tok_row),
            (),
            attrs={"step": step},
            state_updates=("draft_token_ids",),
        )
        cur_hidden = hidden_out
        cur_ids = token

    assert cur_pos is not None
    g.output("final_hidden_states", cur_hidden)
    g.output("final_positions", cur_pos)
    if capture_boundaries:
        _promote_capture_boundaries(g)
    return g.finish()
