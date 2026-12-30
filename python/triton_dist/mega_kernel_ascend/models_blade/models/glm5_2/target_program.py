# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Direct-GraphIR GLM 5.2 Target model authoring (L4: imports only L0 target and L2 ir).

Zero legacy ModelBuilder, BladeGraphBuilder, ContextVar, or hardware-query dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from ...ir import GraphBuilder, Program, SymDim, Value, WeightSpec
from ...target import DType


@dataclass(frozen=True)
class Glm52Config:
    """Pure-data GLM 5.2 architecture configuration (zero legacy graph_builder coupling)."""

    hidden_size: int = 6144
    vocab_size: int = 154880
    num_hidden_layers: int = 78
    first_k_dense_replace: int = 3
    intermediate_size: int = 12288
    moe_intermediate_size: int = 2048
    num_attention_heads: int = 64
    q_lora_rank: int = 2048
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 192
    qk_rope_head_dim: int = 64
    v_head_dim: int = 256
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 2048
    index_topk_freq: int = 4
    index_skip_topk_offset: int = 3
    n_routed_experts: int = 256
    n_shared_experts: int = 1
    num_experts_per_tok: int = 8
    num_nextn_predict_layers: int = 1
    index_share_for_mtp_iteration: bool = True
    rms_norm_eps: float = 1e-5
    routed_scaling_factor: float = 2.5
    max_position_embeddings: int = 202752
    tp_size: int = 1
    tp_rank: int = 0
    ep_size: int = 1
    ep_rank: int = 0
    disable_communication: bool = False
    mtp_layer_start: int | None = None

    def __post_init__(self) -> None:
        if self.num_hidden_layers <= 0 or self.tp_size <= 0 or not 0 <= self.tp_rank < self.tp_size:
            raise ValueError("invalid layer count or TP configuration")
        if self.ep_size <= 0 or not 0 <= self.ep_rank < self.ep_size:
            raise ValueError("invalid EP configuration")
        if self.n_routed_experts % self.ep_size != 0:
            raise ValueError("routed expert count must divide EP size")
        if self.ep_size > 1 and self.tp_size > 1:
            raise NotImplementedError("EP expert parallelism currently requires TP1")
        for dim in (
            self.num_attention_heads,
            self.intermediate_size,
            self.moe_intermediate_size,
            self.vocab_size,
        ):
            if dim % self.tp_size != 0:
                raise ValueError("head, FFN, and vocabulary dimensions must divide TP size")
        if self.kv_lora_rank % 128 != 0:
            raise ValueError("packed MLA KV quantization requires 128-wide scale groups")
        if self.hidden_size % 64 != 0 or (self.moe_intermediate_size // self.tp_size) % 64 != 0:
            raise ValueError("MoE W4A8 requires hidden and local expert dims divisible by 64")
        if self.index_topk_freq <= 0:
            raise ValueError("index_topk_freq must be positive")

    @classmethod
    def from_checkpoint_dict(
        cls,
        data: Mapping[str, Any],
        *,
        layers: int | None = None,
        tp_size: int = 1,
        tp_rank: int = 0,
        ep_size: int = 1,
        ep_rank: int = 0,
        disable_communication: bool = False,
        mtp_layer_start: int | None = None,
    ) -> "Glm52Config":
        """Build a Glm52Config from a HuggingFace config.json mapping."""
        if "num_hidden_layers" not in data:
            raise KeyError("checkpoint config mapping missing required 'num_hidden_layers'")
        ckpt_layers = int(data["num_hidden_layers"])
        eff_layers = int(layers if layers is not None else ckpt_layers)
        eff_mtp_start = max(ckpt_layers, eff_layers) if mtp_layer_start is None else int(mtp_layer_start)
        return cls(
            num_hidden_layers=eff_layers,
            first_k_dense_replace=int(data.get("first_k_dense_replace", 3)),
            hidden_size=int(data.get("hidden_size", 6144)),
            intermediate_size=int(data.get("intermediate_size", 12288)),
            moe_intermediate_size=int(data.get("moe_intermediate_size", 2048)),
            vocab_size=int(data.get("vocab_size", 154880)),
            num_attention_heads=int(data.get("num_attention_heads", 64)),
            q_lora_rank=int(data.get("q_lora_rank", 2048)),
            kv_lora_rank=int(data.get("kv_lora_rank", 512)),
            qk_nope_head_dim=int(data.get("qk_nope_head_dim", 192)),
            qk_rope_head_dim=int(data.get("qk_rope_head_dim", 64)),
            v_head_dim=int(data.get("v_head_dim", 256)),
            index_n_heads=int(data.get("index_n_heads", 32)),
            index_head_dim=int(data.get("index_head_dim", 128)),
            index_topk=int(data.get("index_topk", 2048)),
            index_topk_freq=int(data.get("index_topk_freq", 4)),
            index_skip_topk_offset=int(data.get("index_skip_topk_offset", 3)),
            n_routed_experts=int(data.get("n_routed_experts", 256)),
            num_experts_per_tok=int(data.get("num_experts_per_tok", 8)),
            num_nextn_predict_layers=int(data.get("num_nextn_predict_layers", 1)),
            index_share_for_mtp_iteration=bool(data.get("index_share_for_mtp_iteration", True)),
            routed_scaling_factor=float(data.get("routed_scaling_factor", 2.5)),
            rms_norm_eps=float(data.get("rms_norm_eps", 1e-5)),
            max_position_embeddings=int(data.get("max_position_embeddings", 202752)),
            tp_size=int(tp_size),
            tp_rank=int(tp_rank),
            ep_size=int(ep_size),
            ep_rank=int(ep_rank),
            disable_communication=bool(disable_communication),
            mtp_layer_start=eff_mtp_start,
        )

    @property
    def effective_mtp_layer_start(self) -> int:
        return self.num_hidden_layers if self.mtp_layer_start is None else int(self.mtp_layer_start)

    @property
    def effective_logits_vocab(self) -> int:
        return (self.vocab_size // self.tp_size) if (self.tp_size > 1 and self.disable_communication) else self.vocab_size

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def local_num_heads(self) -> int:
        return self.num_attention_heads // self.tp_size

    @property
    def local_experts(self) -> int:
        return self.n_routed_experts // self.ep_size

    @property
    def kv_record_bytes(self) -> int:
        return self.kv_lora_rank + 2 * self.qk_rope_head_dim + 4 * (self.kv_lora_rank // 128)

    def skips_indexer(self, layer_id: int) -> bool:
        if layer_id >= self.effective_mtp_layer_start:
            return self.index_share_for_mtp_iteration and (layer_id - self.effective_mtp_layer_start) != 0
        return max(layer_id - self.index_skip_topk_offset + 1, 0) % self.index_topk_freq != 0


def _derive_mla_kv_b(weights: Mapping[str, Any], spec: WeightSpec) -> tuple[tuple[int, int, Any], str]:
    """Derive contiguous ``w_kc`` / ``w_vc`` ``(ptr, nbytes, owner)`` from packed ``kv_b_proj.weight``."""
    base = spec.name.rsplit(".", 1)[0] + ".kv_b_proj.weight"
    if base not in weights:
        raise KeyError(f"missing shared MLA weight source {base!r} for {spec.name!r}")
    value = weights[base]
    shape = spec.type.concrete_shape()
    heads = shape[0]
    latent = shape[-1] if spec.weight_layout == "mla_kc" else shape[1]
    if not hasattr(value, "ndim") or value.ndim != 2 or value.shape[1] != latent or value.shape[0] % heads != 0:
        raise ValueError(f"invalid KV-B shape for {spec.name}: {getattr(value, 'shape', type(value))}")
    combined = value.reshape(heads, -1, latent)
    sliced = combined[:, : shape[1], :] if spec.weight_layout == "mla_kc" else combined[:, -shape[2] :, :].transpose(1, 2)
    derived = sliced.contiguous()
    nbytes = int(derived.numel() * derived.element_size())
    return (int(derived.data_ptr()), nbytes, derived), base


class Glm52WeightBinder:
    """L4 model-owned weight binder resolving MLA derived weights before entering L3 Session.

    Eliminates L3 -> L4 callbacks and keys derived caches strictly by source weight-set identity
    (``id(raw_weights)``), so distinct weight sets never silently mix cached MLA projections.
    """

    def __init__(self) -> None:
        # Map id(raw_weights) -> (anchor_key, weakref_or_token, cached_bindings) so GC reuse of
        # an evicted raw_weights dict id() can NEVER serve stale MLA/converted weights.
        self._derived_by_source: dict[int, tuple[Optional[str], Any, dict[str, tuple[Any, tuple[int, int, Any]]]]] = {}

    def clear(self) -> None:
        """Drop all cached derived/converted weight bindings."""
        self._derived_by_source.clear()

    def evict_source_id(self, src_id: int) -> None:
        """Drop cached derived/converted bindings associated with one source weight mapping id."""
        self._derived_by_source.pop(int(src_id), None)

    def _as_binding(val: Any) -> tuple[int, int, Any]:
        if isinstance(val, tuple) and len(val) == 3:
            return val
        if hasattr(val, "data_ptr") and hasattr(val, "numel") and hasattr(val, "element_size"):
            return (int(val.data_ptr()), int(val.numel() * val.element_size()), val)
        raise TypeError(f"weight entry must be (ptr, nbytes, owner) or Tensor, got {type(val).__name__}")

    @staticmethod
    def _expected_torch_dtype(dt: DType) -> Any:
        import torch

        mapping = {
            DType.BF16: torch.bfloat16,
            DType.FP16: torch.float16,
            DType.FP32: torch.float32,
            DType.INT32: torch.int32,
            DType.INT64: torch.int64,
            DType.UINT8: torch.uint8,
            DType.INT8: torch.int8,
            DType.FP8_E4M3: torch.float8_e4m3fn,
            DType.FP8_E8M0: torch.uint8,
        }
        return mapping[dt]

    @staticmethod
    def _convert_weight_tensor(val: Any, wspec: WeightSpec) -> Any:
        """Convert a checkpoint Tensor into the exact physical layout & dtype declared by ``wspec``."""
        import torch

        shape = wspec.type.concrete_shape()
        layout = wspec.weight_layout
        target_dt = Glm52WeightBinder._expected_torch_dtype(wspec.type.dtype)

        if layout == "kn":
            if tuple(val.shape) == (shape[1], shape[0]):
                val = val.transpose(0, 1).contiguous()
        elif layout == "mxfp8":
            if val.ndim == 2:
                if val.dtype != torch.float8_e4m3fn:
                    raise ValueError(f"{wspec.name}: logical MXFP8 weight must be FP8 [N,K], got {val.dtype}")
                n, k = int(val.shape[0]), int(val.shape[1])
                if n % 32 or k % 16:
                    raise ValueError(f"{wspec.name}: MXFP8 NZ layout requires N%32==0 and K%16==0, got {(n, k)}")
                val = val.reshape(n // 32, 32, k // 16, 16).permute(0, 2, 3, 1).contiguous()
        elif layout == "reference_w4":
            if val.dtype not in (torch.uint8, torch.int8):
                raise ValueError(f"{wspec.name}: reference W4 requires packed nibble bytes, got {val.dtype}")
            if val.ndim == 5 and tuple(val.shape) == shape:
                return val
            if val.ndim == 2:
                val = val.unsqueeze(0)
            if val.ndim != 3:
                raise ValueError(f"{wspec.name}: reference W4 source must be packed ND [E,N,K/2] or NZ 5D, got {tuple(val.shape)}")
            groups, n, half_k = int(val.shape[0]), int(val.shape[1]), int(val.shape[2])
            if n % 16 or half_k % 32 or shape != (groups, half_k // 32, n // 16, 16, 32):
                raise ValueError(f"{wspec.name}: W4 checkpoint shape {tuple(val.shape)} disagrees with layout {shape}")
            if val.device.type != "npu":
                raise NotImplementedError("reference W4 packing requires the dtype-aware NPU format cast")
            import torch_npu

            val = val.contiguous().view(torch.uint8)
            val = torch_npu.npu_format_cast(
                val,
                29,
                customize_dtype=torch.float8_e4m3fn,
                input_dtype=torch_npu.float4_e2m1fn_x2,
            )
            return val.reshape(shape)
        elif layout == "mxscale":
            allowed_sc = (torch.uint8, torch.int8, getattr(torch, "float8_e8m0fnu", None))
            if val.dtype not in allowed_sc:
                raise ValueError(f"{wspec.name}: expected encoded E8M0 bytes, got {val.dtype}")
            val = val.contiguous().view(torch.uint8)
            row_shape, width = shape[:-2], shape[-2] * shape[-1]
            logical_shapes = {row_shape + (width,), row_shape + (width - 1,), shape}
            if len(row_shape) > 1 and row_shape[0] == 1:
                logical_shapes.update((row_shape[1:] + (width,), row_shape[1:] + (width - 1,)))
            if tuple(val.shape) not in logical_shapes:
                raise ValueError(f"{wspec.name}: expected output-major scale rows, got {tuple(val.shape)}")
            expected_numel = 1
            for dim in shape:
                expected_numel *= dim
            if val.numel() != expected_numel:
                rows = expected_numel // width
                if val.numel() != rows * (width - 1):
                    raise ValueError(f"{wspec.name}: scale byte count disagrees with kernel layout {shape}")
                val = torch.cat(
                    (
                        val.reshape(rows, width - 1),
                        torch.full((rows, 1), 127, dtype=torch.uint8, device=val.device),
                    ),
                    dim=-1,
                )
            val = val.reshape(shape).contiguous()

        if tuple(val.shape) != shape:
            raise ValueError(f"{wspec.name}: expected shape {shape}, got {tuple(val.shape)}")
        if layout in ("reference_w4", "mxscale") and val.dtype != target_dt:
            raise ValueError(f"{wspec.name}: encoded bytes must not be numerically cast ({val.dtype} != {target_dt})")
        if target_dt == torch.float8_e4m3fn and val.dtype != target_dt:
            raise ValueError(f"{wspec.name}: FP8 data needs its original quantization and scale, got {val.dtype}")
        if val.dtype != target_dt or not val.is_contiguous():
            val = val.to(target_dt).contiguous()
        return val

    @staticmethod
    def _pick_source_anchor(raw_weights: Mapping[str, Any]) -> tuple[Optional[str], Any]:
        """Select a non-derived tensor entry from ``raw_weights`` as a liveness anchor against GC id() reuse."""
        import weakref

        for key, val in raw_weights.items():
            if key.endswith(".kv_b_proj.weight"):
                continue
            target = val[2] if (isinstance(val, tuple) and len(val) == 3) else val
            try:
                return key, weakref.ref(target)
            except TypeError:
                return key, target
        return None, None

    @staticmethod
    def _anchor_matches(raw_weights: Mapping[str, Any], anchor_key: Optional[str], anchor_ref: Any) -> bool:
        import weakref

        if anchor_key is None or anchor_key not in raw_weights:
            return False
        val = raw_weights[anchor_key]
        cur = val[2] if (isinstance(val, tuple) and len(val) == 3) else val
        if isinstance(anchor_ref, weakref.ReferenceType):
            prev = anchor_ref()
            return prev is not None and prev is cur
        return anchor_ref is cur

    def resolve(
        self,
        raw_weights: Mapping[str, Any],
        weight_specs: Mapping[str, WeightSpec],
        *,
        release_sources: bool = False,
    ) -> dict[str, tuple[int, int, Any]]:
        """Resolve every weight in ``weight_specs`` to ``(ptr, nbytes, owner)`` without mutating caller dicts by default.

        When ``release_sources=True`` (used only for runtime-owned checkpoint dicts), converted physical-layout
        bindings replace their raw ND source tensors in-place and ``kv_b_proj.weight`` is popped once both ``w_kc``
        and ``w_vc`` are derived, preventing 2x HBM residency on 16+ layer checkpoints.
        """
        import weakref

        can_release = bool(release_sources and isinstance(raw_weights, dict))
        src_id = id(raw_weights)
        prev_entry = self._derived_by_source.get(src_id)
        if prev_entry is not None and self._anchor_matches(raw_weights, prev_entry[0], prev_entry[1]):
            source_cache = prev_entry[2]
        else:
            a_key, a_ref = self._pick_source_anchor(raw_weights)
            source_cache = {}
            self._derived_by_source[src_id] = (a_key, a_ref, source_cache)

        resolved: dict[str, tuple[int, int, Any]] = {}
        derived_mla_sources: dict[str, set[str]] = {}
        for wname, wspec in weight_specs.items():
            if wspec.weight_layout in ("mla_kc", "mla_vc"):
                if wname in raw_weights:
                    entry = raw_weights[wname]
                    if isinstance(entry, tuple) and len(entry) == 3:
                        resolved[wname] = entry
                    else:
                        conv = Glm52WeightBinder._convert_weight_tensor(entry, wspec)
                        binding = Glm52WeightBinder._as_binding(conv)
                        if can_release:
                            raw_weights[wname] = binding
                        else:
                            try:
                                eref: Any = weakref.ref(entry)
                            except TypeError:
                                eref = entry
                            source_cache[wname] = (eref, binding)
                        resolved[wname] = binding
                    continue
                src_key = wname.rsplit(".", 1)[0] + ".kv_b_proj.weight"
                if src_key in raw_weights:
                    src_obj = raw_weights[src_key]
                    cached = source_cache.get(wname)
                    if cached is not None:
                        c_ref, c_bind = cached
                        c_live = c_ref() if isinstance(c_ref, weakref.ReferenceType) else c_ref
                        if c_live is not None and c_live is src_obj:
                            resolved[wname] = c_bind
                            if can_release:
                                raw_weights[wname] = c_bind
                                derived_mla_sources.setdefault(src_key, set()).add(wspec.weight_layout)
                            continue
                    derived, src_key = _derive_mla_kv_b(raw_weights, wspec)
                    if can_release:
                        raw_weights[wname] = derived
                        derived_mla_sources.setdefault(src_key, set()).add(wspec.weight_layout)
                    else:
                        try:
                            sref: Any = weakref.ref(src_obj)
                        except TypeError:
                            sref = src_obj
                        source_cache[wname] = (sref, derived)
                    resolved[wname] = derived
                    continue
                raise KeyError(f"missing shared MLA weight source {src_key!r} for {wname!r}")
            raw_key = wname
            if wname in raw_weights:
                raw_val = raw_weights[wname]
            elif wname.endswith(".weight_scale") and (wname + "_inv") in raw_weights:
                raw_key = wname + "_inv"
                raw_val = raw_weights[raw_key]
            else:
                raise KeyError(f"missing checkpoint weight {wname!r} (layout={wspec.weight_layout!r})")
            if isinstance(raw_val, tuple) and len(raw_val) == 3:
                resolved[wname] = raw_val
                continue
            cached = source_cache.get(wname)
            if cached is not None:
                c_ref, c_bind = cached
                c_live = c_ref() if isinstance(c_ref, weakref.ReferenceType) else c_ref
                if c_live is not None and c_live is raw_val:
                    resolved[wname] = c_bind
                    if can_release:
                        raw_weights[wname] = c_bind
                        if raw_key != wname:
                            raw_weights.pop(raw_key, None)
                    continue
            conv = Glm52WeightBinder._convert_weight_tensor(raw_val, wspec)
            binding = Glm52WeightBinder._as_binding(conv)
            if can_release:
                raw_weights[wname] = binding
                if raw_key != wname:
                    raw_weights.pop(raw_key, None)
                del raw_val
                del conv
            else:
                try:
                    rref: Any = weakref.ref(raw_val)
                except TypeError:
                    rref = raw_val
                source_cache[wname] = (rref, binding)
            resolved[wname] = binding
        if can_release and derived_mla_sources:
            for src_key, layouts in derived_mla_sources.items():
                if layouts >= {"mla_kc", "mla_vc"}:
                    raw_weights.pop(src_key, None)
        return resolved


def _weight(
    g: GraphBuilder,
    cache: dict[str, Value],
    name: str,
    shape: tuple[int, ...],
    dtype: DType,
    *,
    weight_layout: str = "plain",
) -> Value:
    """Declare a weight once per Program, reusing it cleanly across unrolled MTP steps."""
    if name in cache:
        return cache[name]
    w = g.weight(name, shape, dtype, weight_layout=weight_layout)
    cache[name] = w
    return w


def _mxfp8_linear(
    g: GraphBuilder,
    wcache: dict[str, Value],
    x: Value,
    x_scale: Value,
    *,
    prefix: str,
    in_dim: int,
    out_dim: int,
    trans_b: bool,
    tokens: int | SymDim,
) -> Value:
    if trans_b:
        w = _weight(g, wcache, f"{prefix}.weight", (out_dim, in_dim), DType.FP8_E4M3, weight_layout="plain")
        out_dt = DType.BF16
        op_name = "matmul_mxfp8_colmajor"
    else:
        w = _weight(
            g,
            wcache,
            f"{prefix}.weight",
            (out_dim // 32, in_dim // 16, 16, 32),
            DType.FP8_E4M3,
            weight_layout="mxfp8",
        )
        out_dt = DType.FP32
        op_name = "matmul_mxfp8"
    ws = _weight(
        g,
        wcache,
        f"{prefix}.weight_scale",
        (out_dim, (in_dim + 63) // 64, 2),
        DType.UINT8,
        weight_layout="mxscale",
    )
    (out,) = g.op(op_name, (x, w, x_scale, ws), ((f"{prefix}.out", (tokens, out_dim), out_dt),))
    return out


def _maybe_all_reduce(g: GraphBuilder, x: Value, cfg: Glm52Config, *, name: str) -> Value:
    if cfg.tp_size <= 1 or cfg.disable_communication:
        return x
    (out,) = g.op(
        "all_reduce",
        (x,),
        ((name, x.type.shape, x.type.dtype),),
        attrs={"world_size": cfg.tp_size, "rank": cfg.tp_rank},
    )
    return out


def emit_glm52_decoder_layer(
    g: GraphBuilder,
    cfg: Glm52Config,
    *,
    layer_id: int,
    tokens: int | SymDim,
    num_blocks: int,
    block_size: int,
    hidden: Value,
    residual: Value | None,
    q_seq_len: Value,
    kv_seq_len: Value,
    block_tables: Value,
    slot_mapping: Value,
    mla_sin: Value,
    mla_cos: Value,
    index_positions: Value,
    index_cos_sin: Value,
    kv_state_name: str,
    idx_k_state_name: str | None,
    idx_scale_state_name: str | None,
    prev_topk: Value | None = None,
    run_attention: bool = True,
    force_reuse_topk: bool = False,
    weight_prefix: str | None = None,
    tap_prefix: str | None = None,
    wcache: dict[str, Value] | None = None,
    use_fused_moe_ub: bool = True,
    batch_size: int = 1,
    attn_boundary_out: dict[str, Value] | None = None,
    capture_boundaries: bool = False,
) -> tuple[Value, Value, Value | None]:
    """Emit one GLM 5.2 Dense or MoE decoder layer directly into ``g``."""
    prefix = weight_prefix or f"model.layers.{layer_id}"
    tap = tap_prefix or prefix
    h = cfg.hidden_size
    if wcache is None:
        wcache = {}

    # 1. Input RMSNorm (or fused Add+RMSNorm when residual is present).
    in_norm_w = _weight(g, wcache, f"{prefix}.input_layernorm.weight", (h,), DType.BF16)
    if residual is None:
        residual = hidden
        (norm_h,) = g.op(
            "rms_norm",
            (hidden, in_norm_w),
            ((f"{tap}.input_norm", (tokens, h), DType.BF16),),
            attrs={"rms_eps": cfg.rms_norm_eps},
        )
    else:
        norm_h, residual, _in_rstd = g.op(
            "add_rms_norm",
            (hidden, residual, in_norm_w),
            (
                (f"{tap}.input_norm", (tokens, h), DType.BF16),
                (f"{tap}.input_res", (tokens, h), DType.BF16),
                (f"{tap}.input_rstd", (tokens, 1), DType.FP32),
            ),
            attrs={"rms_eps": cfg.rms_norm_eps},
        )
    g.record(f"{tap}.input_norm", norm_h)

    topk = prev_topk
    # 2. MLA + DSA Sparse Attention.
    if run_attention:
        attn_pfx = f"{prefix}.self_attn"
        attn_tap = f"{tap}.self_attn"
        scale_cols = (h + 63) // 64
        x_q, x_scale = g.op(
            "dynamic_mx_quant",
            (norm_h,),
            (
                (f"{attn_tap}.x_fp8", (tokens, h), DType.FP8_E4M3),
                (f"{attn_tap}.x_scale", (tokens, scale_cols, 2), DType.UINT8),
            ),
        )
        q_a = _mxfp8_linear(
            g, wcache, x_q, x_scale, prefix=f"{attn_pfx}.q_a_proj", in_dim=h, out_dim=cfg.q_lora_rank, trans_b=False, tokens=tokens
        )
        g.record(f"{attn_tap}.q_a", q_a)

        q_norm_w = _weight(g, wcache, f"{attn_pfx}.q_a_layernorm.weight", (cfg.q_lora_rank,), DType.BF16)
        q_a_fp8, q_scale = g.op(
            "rms_norm_dynamic_mxfp8",
            (q_a, q_norm_w),
            (
                (f"{attn_tap}.q_a_quantized", (tokens, cfg.q_lora_rank), DType.FP8_E4M3),
                (f"{attn_tap}.q_a_scale_raw", (tokens, (cfg.q_lora_rank + 63) // 64, 2), DType.UINT8),
            ),
            attrs={"rms_eps": cfg.rms_norm_eps},
        )
        q_scale_sem = g.view(
            q_scale,
            shape=(tokens, ((cfg.q_lora_rank + 63) // 64) * 2),
            dtype=DType.FP8_E8M0,
            name=f"{attn_tap}.q_a_scale",
        )
        g.record(f"{attn_tap}.q_a_quantized", q_a_fp8)
        g.record(f"{attn_tap}.q_a_scale", q_scale_sem)

        q_b = _mxfp8_linear(
            g,
            wcache,
            q_a_fp8,
            q_scale,
            prefix=f"{attn_pfx}.q_b_proj",
            in_dim=cfg.q_lora_rank,
            out_dim=cfg.local_num_heads * cfg.qk_head_dim,
            trans_b=False,
            tokens=tokens,
        )
        w_kc = _weight(
            g,
            wcache,
            f"{attn_pfx}.w_kc",
            (cfg.local_num_heads, cfg.qk_nope_head_dim, cfg.kv_lora_rank),
            DType.BF16,
            weight_layout="mla_kc",
        )
        (q_rope,) = g.op(
            "matmul_rope",
            (q_b, w_kc, mla_sin, mla_cos),
            ((f"{attn_tap}.q", (tokens, cfg.local_num_heads, cfg.kv_lora_rank + cfg.qk_rope_head_dim), DType.BF16),),
        )
        g.record(f"{attn_tap}.q", q_rope)

        kv_a_dim = cfg.kv_lora_rank + cfg.qk_rope_head_dim
        kv_a = _mxfp8_linear(
            g, wcache, x_q, x_scale, prefix=f"{attn_pfx}.kv_a_proj_with_mqa", in_dim=h, out_dim=kv_a_dim, trans_b=False, tokens=tokens
        )
        g.record(f"{attn_tap}.kv_a", kv_a)
        kv_norm_w = _weight(g, wcache, f"{attn_pfx}.kv_a_layernorm.weight", (cfg.kv_lora_rank,), DType.BF16)
        kv_state_cur = g.state_current(kv_state_name)
        (kv_state_next,) = g.op(
            "rms_norm_rope_scatter",
            (kv_a, kv_norm_w, mla_sin, mla_cos, kv_state_cur, slot_mapping),
            (),
            attrs={"rms_eps": cfg.rms_norm_eps, "rope_size": cfg.qk_rope_head_dim},
            state_updates=(kv_state_name,),
        )

        # DSA Indexer or cross-layer Top-K reuse.
        if force_reuse_topk or cfg.skips_indexer(layer_id):
            if prev_topk is None:
                raise ValueError(f"layer {layer_id} requires prev_topk for DSA top-k reuse")
            topk = prev_topk
        else:
            if idx_k_state_name is None or idx_scale_state_name is None:
                raise ValueError(f"layer {layer_id} runs DSAIndexer and requires index cache state ports")
            idx_pfx = f"{attn_pfx}.indexer"
            idx_tap = f"{attn_tap}.indexer"
            idx_q = _mxfp8_linear(
                g,
                wcache,
                q_a_fp8,
                q_scale,
                prefix=f"{idx_pfx}.wq_b",
                in_dim=cfg.q_lora_rank,
                out_dim=cfg.index_n_heads * cfg.index_head_dim,
                trans_b=True,
                tokens=tokens,
            )
            wk_w = _weight(g, wcache, f"{idx_pfx}.wk.weight", (cfg.index_head_dim, h), DType.BF16)
            (idx_k,) = g.op(
                "matmul_colmajor", (norm_h, wk_w), ((f"{idx_tap}.wk", (tokens, cfg.index_head_dim), DType.BF16),)
            )
            # Baseline GLM 5.2 layernorm.py:60-61 uses FP32 gamma/beta for indexer k_norm.
            # L1-A supplies the normalized_shape workspace at ios[1] so semantic IR holds no placeholder consts.
            ln_g = _weight(g, wcache, f"{idx_pfx}.k_norm.weight", (cfg.index_head_dim,), DType.FP32)
            ln_b = _weight(g, wcache, f"{idx_pfx}.k_norm.bias", (cfg.index_head_dim,), DType.FP32)
            idx_k_norm, _ln_mean, _ln_rstd = g.op(
                "layer_norm_v4",
                (idx_k, ln_g, ln_b),
                (
                    (f"{idx_tap}.k_norm", (tokens, cfg.index_head_dim), DType.BF16),
                    (f"{idx_tap}.k_norm_mean", (tokens, 1), DType.FP32),
                    (f"{idx_tap}.k_norm_rstd", (tokens, 1), DType.FP32),
                ),
                attrs={"epsilon": cfg.rms_norm_eps, "normalized_shape": cfg.index_head_dim},
            )
            idx_q_3d = g.view(idx_q, shape=(tokens, cfg.index_n_heads, cfg.index_head_dim), name=f"{idx_tap}.q3d")
            idx_k_3d = g.view(idx_k_norm, shape=(tokens, 1, cfg.index_head_dim), name=f"{idx_tap}.k3d")
            rope_q, rope_k = g.op(
                "indexer_rope",
                (index_positions, idx_q_3d, idx_k_3d, index_cos_sin),
                (
                    (f"{idx_tap}.rope_q", (tokens, cfg.index_n_heads, cfg.index_head_dim), DType.BF16),
                    (f"{idx_tap}.rope_k", (tokens, 1, cfg.index_head_dim), DType.BF16),
                ),
            )
            g.record(f"{idx_tap}.rope_q", rope_q)
            g.record(f"{idx_tap}.rope_k", rope_k)
            rope_q_2d = g.view(
                rope_q, shape=(tokens * cfg.index_n_heads, cfg.index_head_dim), name=f"{idx_tap}.rq2d"
            )
            iq_fp8_2d, iq_sc_1d = g.op(
                "dynamic_quant_v2",
                (rope_q_2d,),
                (
                    (f"{idx_tap}.iq_fp8_2d", (tokens * cfg.index_n_heads, cfg.index_head_dim), DType.FP8_E4M3),
                    (f"{idx_tap}.iq_sc_1d", (tokens * cfg.index_n_heads,), DType.FP32),
                ),
            )
            iq_fp8 = g.view(
                iq_fp8_2d, shape=(tokens, cfg.index_n_heads, cfg.index_head_dim), name=f"{idx_tap}.iq_fp8"
            )
            rope_k_2d = g.view(rope_k, shape=(tokens, cfg.index_head_dim), name=f"{idx_tap}.rk2d")
            ik_fp8, ik_sc_1d = g.op(
                "dynamic_quant_v2",
                (rope_k_2d,),
                (
                    (f"{idx_tap}.ik_fp8", (tokens, cfg.index_head_dim), DType.FP8_E4M3),
                    (f"{idx_tap}.ik_sc_1d", (tokens,), DType.FP32),
                ),
            )
            ik_sc = g.view(ik_sc_1d, shape=(tokens, 1), name=f"{idx_tap}.ik_sc")
            (ik_cache_next,) = g.op(
                "scatter_update",
                (g.state_current(idx_k_state_name), slot_mapping, ik_fp8),
                (),
                state_updates=(idx_k_state_name,),
            )
            (ik_sc_next,) = g.op(
                "scatter_update",
                (g.state_current(idx_scale_state_name), slot_mapping, ik_sc),
                (),
                state_updates=(idx_scale_state_name,),
            )
            wproj_w = _weight(g, wcache, f"{idx_pfx}.weights_proj.weight", (cfg.index_n_heads, h), DType.BF16)
            (idx_w,) = g.op(
                "matmul_colmajor", (norm_h, wproj_w), ((f"{idx_tap}.weights", (tokens, cfg.index_n_heads), DType.BF16),)
            )
            ik_4d = g.view(ik_cache_next, shape=(num_blocks, block_size, 1, cfg.index_head_dim), name=f"{idx_tap}.k4d")
            ik_sc_3d = g.view(ik_sc_next, shape=(num_blocks, block_size, 1), name=f"{idx_tap}.ks3d")
            if tokens % batch_size != 0:
                raise ValueError(f"tokens={tokens} must be divisible by batch_size={batch_size}")
            s1 = tokens // batch_size
            iq_in = g.view(iq_fp8, shape=(batch_size, s1, cfg.index_n_heads, cfg.index_head_dim), name=f"{idx_tap}.iq4d")
            iw_in = g.view(idx_w, shape=(batch_size, s1, cfg.index_n_heads), name=f"{idx_tap}.iw3d")
            iqs_in = g.view(iq_sc_1d, shape=(batch_size, s1, cfg.index_n_heads), name=f"{idx_tap}.iqs3d")
            (topk_4d,) = g.op(
                "quant_lightning_indexer",
                (iq_in, ik_4d, iw_in, iqs_in, ik_sc_3d, q_seq_len, kv_seq_len, block_tables),
                ((f"{idx_tap}.topk4d", (batch_size, s1, 1, cfg.index_topk), DType.INT32),),
                attrs={"topk": cfg.index_topk, "sparse_mode": 3, "key_layout": "PA_BSND"},
            )
            topk = g.view(topk_4d, shape=(tokens, 1, cfg.index_topk), name=f"{idx_tap}.topk")

        topk_2d = g.view(topk, shape=(tokens, cfg.index_topk), name=f"{attn_tap}.topk")
        g.record(f"{attn_tap}.topk", topk_2d)

        # Kernel ios layout: [key, sparse_indices, query, actual_kv, block_table, out].
        if tokens % batch_size != 0:
            raise ValueError(f"tokens={tokens} must be divisible by batch_size={batch_size}")
        s1 = tokens // batch_size
        topk_fa = g.view(topk, shape=(batch_size, s1, 1, cfg.index_topk), name=f"{attn_tap}.topk4d")
        q_fa = g.view(
            q_rope,
            shape=(batch_size, s1, cfg.local_num_heads, cfg.kv_lora_rank + cfg.qk_rope_head_dim),
            name=f"{attn_tap}.q4d",
        )
        (attn_latent_4d,) = g.op(
            "kv_quant_sparse_flash_attention",
            (kv_state_next, topk_fa, q_fa, kv_seq_len, block_tables),
            ((f"{attn_tap}.latent4d", (batch_size, s1, cfg.local_num_heads, cfg.kv_lora_rank), DType.BF16),),
            attrs={"softmax_scale": float(cfg.qk_head_dim**-0.5), "sparse_mode": 3, "rope_dim": cfg.qk_rope_head_dim},
        )
        attn_latent = g.view(
            attn_latent_4d,
            shape=(tokens, cfg.local_num_heads, cfg.kv_lora_rank),
            name=f"{attn_tap}.latent",
        )
        g.record(f"{attn_tap}.latent", attn_latent)
        if attn_boundary_out is not None:
            attn_boundary_out["query"] = q_fa
            attn_boundary_out["indices"] = topk_2d
            attn_boundary_out["block_table"] = block_tables
            attn_boundary_out["query_lengths"] = q_seq_len
            attn_boundary_out["kv_lengths"] = kv_seq_len
            attn_boundary_out["latent"] = attn_latent
        w_vc = _weight(
            g,
            wcache,
            f"{attn_pfx}.w_vc",
            (cfg.local_num_heads, cfg.kv_lora_rank, cfg.v_head_dim),
            DType.BF16,
            weight_layout="mla_vc",
        )
        (attn_v,) = g.op(
            "matmul_transpose",
            (attn_latent, w_vc),
            ((f"{attn_tap}.value_projection", (tokens, cfg.local_num_heads, cfg.v_head_dim), DType.BF16),),
        )
        v_flat = g.view(attn_v, shape=(tokens, cfg.local_num_heads * cfg.v_head_dim), name=f"{attn_tap}.vflat")
        g.record(f"{attn_tap}.value_projection", v_flat)
        v_fp8, v_sc = g.op(
            "dynamic_mx_quant",
            (v_flat,),
            (
                (f"{attn_tap}.v_fp8", (tokens, cfg.local_num_heads * cfg.v_head_dim), DType.FP8_E4M3),
                (f"{attn_tap}.v_sc", (tokens, (cfg.local_num_heads * cfg.v_head_dim + 63) // 64, 2), DType.UINT8),
            ),
        )
        o_proj = _mxfp8_linear(
            g,
            wcache,
            v_fp8,
            v_sc,
            prefix=f"{attn_pfx}.o_proj",
            in_dim=cfg.local_num_heads * cfg.v_head_dim,
            out_dim=h,
            trans_b=True,
            tokens=tokens,
        )
        attn_out = _maybe_all_reduce(g, o_proj, cfg, name=f"{attn_tap}.all_reduce")
        g.record(f"{tap}.attention", attn_out)
    else:
        attn_out = norm_h

    # 3. Post-attention Add+RMSNorm.
    post_w = _weight(g, wcache, f"{prefix}.post_attention_layernorm.weight", (h,), DType.BF16)
    mlp_in, residual, _post_rstd = g.op(
        "add_rms_norm",
        (attn_out, residual, post_w),
        (
            (f"{tap}.post_attention_norm", (tokens, h), DType.BF16),
            (f"{tap}.post_res", (tokens, h), DType.BF16),
            (f"{tap}.post_rstd", (tokens, 1), DType.FP32),
        ),
        attrs={"rms_eps": cfg.rms_norm_eps},
    )
    g.record(f"{tap}.post_attention_norm", mlp_in)
    g.record(f"{tap}.residual", residual)

    # 4. Dense MLP vs MoE FFN.
    is_moe = layer_id >= cfg.first_k_dense_replace or layer_id >= cfg.num_hidden_layers
    mlp_pfx = f"{prefix}.mlp"
    mlp_tap = f"{tap}.mlp"
    if not is_moe:
        w_inter = cfg.intermediate_size // cfg.tp_size
        mx_x, mx_s = g.op(
            "dynamic_mx_quant",
            (mlp_in,),
            (
                (f"{mlp_tap}.x_fp8", (tokens, h), DType.FP8_E4M3),
                (f"{mlp_tap}.x_sc", (tokens, (h + 63) // 64, 2), DType.UINT8),
            ),
        )
        gate_up = _mxfp8_linear(
            g, wcache, mx_x, mx_s, prefix=f"{mlp_pfx}.gate_up_proj", in_dim=h, out_dim=2 * w_inter, trans_b=True, tokens=tokens
        )
        g.record(f"{mlp_tap}.gate_up", gate_up)
        (act,) = g.op("swiglu", (gate_up,), ((f"{mlp_tap}.swiglu", (tokens, w_inter), DType.BF16),))
        g.record(f"{mlp_tap}.swiglu", act)
        ax, a_s = g.op(
            "dynamic_mx_quant",
            (act,),
            (
                (f"{mlp_tap}.a_fp8", (tokens, w_inter), DType.FP8_E4M3),
                (f"{mlp_tap}.a_sc", (tokens, (w_inter + 63) // 64, 2), DType.UINT8),
            ),
        )
        down = _mxfp8_linear(
            g, wcache, ax, a_s, prefix=f"{mlp_pfx}.down_proj", in_dim=w_inter, out_dim=h, trans_b=True, tokens=tokens
        )
        mlp_out = _maybe_all_reduce(g, down, cfg, name=f"{mlp_tap}.all_reduce")
    else:
        gate_w = _weight(g, wcache, f"{mlp_pfx}.gate.weight", (cfg.n_routed_experts, h), DType.BF16)
        gate_b = _weight(g, wcache, f"{mlp_pfx}.gate.e_score_correction_bias", (cfg.n_routed_experts,), DType.FP32)
        (router_logits,) = g.op(
            "matmul_f32_bf16",
            (mlp_in, gate_w),
            ((f"{mlp_tap}.router_logits", (tokens, cfg.n_routed_experts), DType.FP32),),
        )
        g.record(f"{mlp_tap}.gate.logits", router_logits)
        topk_w, expert_idx, _scores = g.op(
            "moe_gating_topk",
            (router_logits, gate_b),
            (
                (f"{mlp_tap}.topk_weights", (tokens, cfg.num_experts_per_tok), DType.FP32),
                (f"{mlp_tap}.expert_ids", (tokens, cfg.num_experts_per_tok), DType.INT32),
                (f"{mlp_tap}.router_scores", (tokens, cfg.n_routed_experts), DType.FP32),
            ),
            attrs={"topk": cfg.num_experts_per_tok},
        )
        g.record(f"{mlp_tap}.gate.expert_ids", expert_idx)
        g.record(f"{mlp_tap}.gate.topk_weights", topk_w)

        # Shared expert branch.
        sh_w = cfg.n_shared_experts * cfg.moe_intermediate_size // cfg.tp_size
        sh_x, sh_s = g.op(
            "dynamic_mx_quant",
            (mlp_in,),
            (
                (f"{mlp_tap}.sh_fp8", (tokens, h), DType.FP8_E4M3),
                (f"{mlp_tap}.sh_sc", (tokens, (h + 63) // 64, 2), DType.UINT8),
            ),
        )
        sh_gu = _mxfp8_linear(
            g, wcache, sh_x, sh_s, prefix=f"{mlp_pfx}.shared_experts.gate_up_proj", in_dim=h, out_dim=2 * sh_w, trans_b=True, tokens=tokens
        )
        g.record(f"{mlp_tap}.shared_experts.gate_up", sh_gu)
        sh_q, sh_qs, _sh_orig = g.op(
            "swiglu_group_quant",
            (sh_gu,),
            (
                (f"{mlp_tap}.sh_q", (tokens, sh_w), DType.FP8_E4M3),
                (f"{mlp_tap}.sh_qs", (tokens, (sh_w + 63) // 64, 2), DType.UINT8),
                (f"{mlp_tap}.sh_orig", (tokens, sh_w), DType.BF16),
            ),
        )
        g.record(f"{mlp_tap}.shared_experts.swiglu", _sh_orig)
        shared_out = _mxfp8_linear(
            g, wcache, sh_q, sh_qs, prefix=f"{mlp_pfx}.shared_experts.down_proj", in_dim=sh_w, out_dim=h, trans_b=True, tokens=tokens
        )
        g.record(f"{mlp_tap}.shared_experts.output", shared_out)

        if not isinstance(tokens, int):
            raise TypeError("MoE routing expansion requires concrete integer tokens (specialize before MoE)")
        total_routed = tokens * cfg.num_experts_per_tok
        aligned_routed = ((total_routed + 7) // 8) * 8
        # Pin sort/count outputs (including INT64 group_list) so memory planner never reuses them.
        order, inverse, cumsum, active = g.op(
            "moe_sort_expertidx_and_token_count",
            (expert_idx,),
            (
                (f"{mlp_tap}.order", (2 * aligned_routed + 512,), DType.INT32),
                (f"{mlp_tap}.inverse", (total_routed,), DType.INT32),
                (f"{mlp_tap}.counts", (cfg.n_routed_experts,), DType.INT64),
                (f"{mlp_tap}.active", (cfg.n_routed_experts + 1,), DType.INT32),
            ),
            pin_outputs=True,
        )
        expanded, exp_scale = g.op(
            "moe_init_routing_v3",
            (mlp_in, expert_idx, inverse, order),
            (
                (f"{mlp_tap}.expanded", (total_routed, h), DType.FP8_E4M3),
                (f"{mlp_tap}.exp_scale", (total_routed, h // 64, 2), DType.UINT8),
            ),
            attrs={"topk": cfg.num_experts_per_tok, "num_experts": cfg.n_routed_experts},
        )
        (row_idx,) = g.op("abs", (inverse,), ((f"{mlp_tap}.row_idx", (total_routed,), DType.INT32),))
        g.record(f"{mlp_tap}.experts.counts", cumsum)
        g.record(f"{mlp_tap}.experts.row_indices", row_idx)

        exp_inter = cfg.moe_intermediate_size // cfg.tp_size
        local_e = cfg.local_experts
        up_w = _weight(
            g,
            wcache,
            f"{mlp_pfx}.experts.up_proj.weight",
            (local_e, h // 64, (2 * exp_inter) // 16, 16, 32),
            DType.UINT8,
            weight_layout="reference_w4",
        )
        up_sc = _weight(
            g,
            wcache,
            f"{mlp_pfx}.experts.up_proj.weight_scale",
            (local_e, 2 * exp_inter, (h + 63) // 64, 2),
            DType.UINT8,
            weight_layout="mxscale",
        )
        dn_w = _weight(
            g,
            wcache,
            f"{mlp_pfx}.experts.down_proj.weight",
            (local_e, exp_inter // 64, h // 16, 16, 32),
            DType.UINT8,
            weight_layout="reference_w4",
        )
        dn_sc = _weight(
            g,
            wcache,
            f"{mlp_pfx}.experts.down_proj.weight_scale",
            (local_e, h, (exp_inter + 63) // 64, 2),
            DType.UINT8,
            weight_layout="mxscale",
        )

        if cfg.ep_size > 1:
            ep_attrs = {
                "rank": cfg.ep_rank,
                "rank_size": cfg.ep_size,
                "ep_size": cfg.ep_size,
                "global_expert_num": cfg.n_routed_experts,
                "send_rows": total_routed,
                "hidden": h,
            }
            (ep_matrix,) = g.op(
                "moe_metadata_exchange",
                (cumsum,),
                ((f"{mlp_tap}.ep_matrix", (cfg.n_routed_experts, cfg.ep_size), DType.INT64),),
                attrs=ep_attrs,
            )
            recv_rows = total_routed * cfg.ep_size
            recv_x, recv_sc, local_cumsum, local_active = g.op(
                "moe_dispatch",
                (expanded, exp_scale, ep_matrix),
                (
                    (f"{mlp_tap}.recv_x", (recv_rows, h), DType.FP8_E4M3),
                    (f"{mlp_tap}.recv_sc", (recv_rows, h // 64, 2), DType.UINT8),
                    (f"{mlp_tap}.local_cumsum", (local_e,), DType.INT64),
                    (f"{mlp_tap}.local_active", (local_e + 1,), DType.INT32),
                ),
                attrs=ep_attrs,
                pin_outputs=True,
            )
            # Full 9-slot grouped_matmul_w4a8 & 7-slot grouped swiglu_group_quant with INT64 expert dependency ports.
            gate_up_e, ready_up = g.op(
                "grouped_matmul_w4a8",
                (recv_x, up_w, local_cumsum, recv_sc, up_sc, local_active, local_cumsum),
                (
                    (f"{mlp_tap}.gate_up", (recv_rows, 2 * exp_inter), DType.BF16),
                    (f"{mlp_tap}.ready_up", (local_e,), DType.INT64),
                ),
            )
            q_e, qs_e, _orig_e, ready_act = g.op(
                "swiglu_group_quant",
                (gate_up_e, local_cumsum, ready_up),
                (
                    (f"{mlp_tap}.q_e", (recv_rows, exp_inter), DType.FP8_E4M3),
                    (f"{mlp_tap}.qs_e", (recv_rows, exp_inter // 64, 2), DType.UINT8),
                    (f"{mlp_tap}.orig_e", (recv_rows, exp_inter), DType.BF16),
                    (f"{mlp_tap}.ready_act", (local_e,), DType.INT64),
                ),
            )
            down_local, _ready_dn = g.op(
                "grouped_matmul_w4a8",
                (q_e, dn_w, local_cumsum, qs_e, dn_sc, local_active, ready_act),
                (
                    (f"{mlp_tap}.down_local", (recv_rows, h), DType.BF16),
                    (f"{mlp_tap}.ready_dn", (local_e,), DType.INT64),
                ),
            )
            (down_ret,) = g.op(
                "moe_combine",
                (down_local, ep_matrix),
                ((f"{mlp_tap}.combine", (total_routed, h), DType.BF16),),
                attrs=ep_attrs,
            )
            # Semantic 5 inputs; L1-A inserts null skip2/bias workspaces at ios[3..4] -> 8 total slots.
            (routed_out,) = g.op(
                "moe_finalize_routing_v2",
                (down_ret, row_idx, shared_out, topk_w, expert_idx),
                ((f"{mlp_tap}.routed_out", (tokens, h), DType.BF16),),
                attrs={
                    "topk": cfg.num_experts_per_tok,
                    "skip1_null": False,
                    "routed_scaling_factor": cfg.routed_scaling_factor,
                },
            )
            g.record(f"{mlp_tap}.experts.gate_up", gate_up_e)
            g.record(f"{mlp_tap}.experts.swiglu", _orig_e)
            g.record(f"{mlp_tap}.experts.down", down_local)
            g.record(f"{mlp_tap}.experts.output", routed_out)
        elif use_fused_moe_ub:
            # Kernel expects 7 inputs: [expanded, up_w, cumsum, exp_scale, up_sc, active, depend],
            # and ready_e is INT64[n_routed_experts] matching GroupedMatmulGateupSwigluUbW4A8Spec.
            # Enable dump_intermediates ONLY when capture_boundaries=True (ordinary inference keeps zero extra GM writeback).
            gu_attrs = {"dump_intermediates": True} if capture_boundaries else {}
            dn_attrs: dict[str, Any] = {"routed_scale": cfg.routed_scaling_factor}
            if capture_boundaries:
                dn_attrs["dump_intermediates"] = True
            _gu, q_e, qs_e, _orig_e, ready_e = g.op(
                "grouped_matmul_gateup_swiglu_ub",
                (expanded, up_w, cumsum, exp_scale, up_sc, active, active),
                (
                    (f"{mlp_tap}.gate_up", (total_routed, 2 * exp_inter), DType.BF16),
                    (f"{mlp_tap}.q_e", (total_routed, exp_inter), DType.FP8_E4M3),
                    (f"{mlp_tap}.qs_e", (total_routed, exp_inter // 64, 2), DType.UINT8),
                    (f"{mlp_tap}.orig_e", (total_routed, exp_inter), DType.BF16),
                    (f"{mlp_tap}.ready_e", (cfg.n_routed_experts,), DType.INT64),
                ),
                attrs=gu_attrs,
            )
            _dn, routed_out = g.op(
                "grouped_matmul_finalize_ub",
                (q_e, dn_w, cumsum, qs_e, dn_sc, active, ready_e, row_idx, expert_idx, topk_w, shared_out),
                (
                    (f"{mlp_tap}.down", (total_routed, h), DType.BF16),
                    (f"{mlp_tap}.routed_out", (tokens, h), DType.BF16),
                ),
                attrs=dn_attrs,
            )
            g.record(f"{mlp_tap}.experts.gate_up", _gu)
            g.record(f"{mlp_tap}.experts.swiglu", _orig_e)
            g.record(f"{mlp_tap}.experts.down", _dn)
            g.record(f"{mlp_tap}.experts.output", routed_out)
        else:
            # Unfused non-EP MoE chain with explicit INT64 expert dependency tokens.
            gate_up_e, ready_up = g.op(
                "grouped_matmul_w4a8",
                (expanded, up_w, cumsum, exp_scale, up_sc, active, cumsum),
                (
                    (f"{mlp_tap}.gate_up", (total_routed, 2 * exp_inter), DType.BF16),
                    (f"{mlp_tap}.ready_up", (local_e,), DType.INT64),
                ),
            )
            q_e, qs_e, _orig_e, ready_act = g.op(
                "swiglu_group_quant",
                (gate_up_e, cumsum, ready_up),
                (
                    (f"{mlp_tap}.q_e", (total_routed, exp_inter), DType.FP8_E4M3),
                    (f"{mlp_tap}.qs_e", (total_routed, exp_inter // 64, 2), DType.UINT8),
                    (f"{mlp_tap}.orig_e", (total_routed, exp_inter), DType.BF16),
                    (f"{mlp_tap}.ready_act", (local_e,), DType.INT64),
                ),
            )
            down_local, _ready_dn = g.op(
                "grouped_matmul_w4a8",
                (q_e, dn_w, cumsum, qs_e, dn_sc, active, ready_act),
                (
                    (f"{mlp_tap}.down_local", (total_routed, h), DType.BF16),
                    (f"{mlp_tap}.ready_dn", (local_e,), DType.INT64),
                ),
            )
            (routed_out,) = g.op(
                "moe_finalize_routing_v2",
                (down_local, row_idx, shared_out, topk_w, expert_idx),
                ((f"{mlp_tap}.routed_out", (tokens, h), DType.BF16),),
                attrs={
                    "topk": cfg.num_experts_per_tok,
                    "skip1_null": False,
                    "routed_scaling_factor": cfg.routed_scaling_factor,
                },
            )
            g.record(f"{mlp_tap}.experts.gate_up", gate_up_e)
            g.record(f"{mlp_tap}.experts.swiglu", _orig_e)
            g.record(f"{mlp_tap}.experts.down", down_local)
            g.record(f"{mlp_tap}.experts.output", routed_out)
        mlp_out = _maybe_all_reduce(g, routed_out, cfg, name=f"{mlp_tap}.all_reduce")

    g.record(f"{mlp_tap}.output", mlp_out)
    g.record(f"{tap}.hidden", mlp_out)
    return mlp_out, residual, topk


def _promote_capture_boundaries(g: GraphBuilder) -> None:
    """Export all recorded semantic boundaries, norm IOs, and indexer operands as explicit GraphIR outputs.

    Invoked ONLY when ``capture_boundaries=True`` (ordinary inference mode incurs zero extra pinning).
    """
    for name, val in g.diagnostic_items():
        if not g.has_output(name):
            g.output(name, val)
    norm_idx = 0
    idx_idx = 0
    indexer_labels = ("query", "key", "weights", "query_scale", "key_scale", "query_lengths", "kv_lengths", "page_table")
    for op_name, in_vals, out_vals in g.op_io_values():
        if op_name.endswith("rms_norm"):
            for role, vals in (("input", in_vals), ("output", out_vals)):
                for slot, val in enumerate(vals):
                    out_name = f"normalization.{norm_idx}.{role}_{slot}"
                    if not g.has_output(out_name):
                        g.output(out_name, val)
            norm_idx += 1
        elif op_name.endswith("quant_lightning_indexer"):
            for label, val in zip(indexer_labels, in_vals):
                out_name = f"indexer.{idx_idx}.{label}"
                if not g.has_output(out_name):
                    g.output(out_name, val)
            idx_idx += 1


def build_glm52_target_program(
    cfg: Glm52Config,
    *,
    tokens: int,
    num_blocks: int,
    block_size: int = 128,
    max_blocks: int | None = None,
    batch_size: int = 1,
    index_rope_table_len: int | None = None,
    run_attention: bool = True,
    use_inputs_embeds: bool = False,
    start_layer: int = 0,
    end_layer: int | None = None,
    use_fused_moe_ub: bool = True,
    capture_boundaries: bool = False,
    entry: str = "glm52_target",
) -> Program:
    """Build the complete GLM 5.2 Target forward graph directly in GraphIR (zero legacy builders).

    Supports:
    - Full absolute-position ``index_cos_sin_cache`` capacity ``index_rope_table_len`` (default ``cfg.max_position_embeddings``);
    - ``batch_size >= 1`` per-request ``q_seq_len``/``kv_seq_len``/``block_tables`` and 4-D BSND attention;
    - ``max_blocks != num_blocks`` (page table width decoupled from physical KV cache block capacity);
    - ``use_inputs_embeds=True`` (alternative embedding input path);
    - ``start_layer`` / ``end_layer`` with distinct entry/exit GM handoff ports (``in_*`` / ``out_*``) including ``out_topk_indices`` when the next layer reuses DSA top-k.
    """
    eff_max_blocks = num_blocks if max_blocks is None else int(max_blocks)
    eff_end = cfg.num_hidden_layers if end_layer is None else int(end_layer)
    eff_rope_len = cfg.max_position_embeddings if index_rope_table_len is None else int(index_rope_table_len)
    if tokens <= 0 or num_blocks <= 0 or block_size <= 0 or eff_max_blocks <= 0 or batch_size <= 0 or eff_rope_len <= 0:
        raise ValueError("tokens, batch_size, num_blocks, max_blocks, block_size, and index_rope_table_len must be positive")
    if tokens % batch_size != 0:
        raise ValueError(f"tokens={tokens} must be divisible by batch_size={batch_size}")
    if not (0 <= start_layer < eff_end <= cfg.num_hidden_layers):
        raise ValueError(f"invalid layer range [{start_layer}, {eff_end}) for {cfg.num_hidden_layers} layers")
    g = GraphBuilder(entry=entry)

    if start_layer > 0:
        hidden = g.input("in_hidden_states", (tokens, cfg.hidden_size), DType.BF16)
        residual: Value | None = g.input("in_residual", (tokens, cfg.hidden_size), DType.BF16)
    elif use_inputs_embeds:
        hidden = g.input("inputs_embeds", (tokens, cfg.hidden_size), DType.BF16)
        residual = None
    else:
        input_ids = g.input("input_ids", (tokens,), DType.INT32)
        embed_w = g.weight("model.embed_tokens.weight", (cfg.vocab_size, cfg.hidden_size), DType.BF16)
        (hidden,) = g.op("gather_v2", (embed_w, input_ids), (("embedding", (tokens, cfg.hidden_size), DType.BF16),))
        g.record("embedding", hidden)
        residual = None

    q_seq_len = g.input("q_seq_len", (batch_size,), DType.INT32)
    kv_seq_len = g.input("kv_seq_len", (batch_size,), DType.INT32)
    block_tables = g.input("block_tables", (batch_size, eff_max_blocks), DType.INT32)
    slot_mapping = g.input("slot_mapping", (tokens, 1), DType.INT64)
    mla_sin = g.input("mla_sin_cache", (tokens, cfg.qk_rope_head_dim), DType.BF16)
    mla_cos = g.input("mla_cos_cache", (tokens, cfg.qk_rope_head_dim), DType.BF16)
    idx_pos = g.input("index_rope_positions", (tokens,), DType.INT64)
    idx_cs = g.input("index_cos_sin_cache", (eff_rope_len, 64), DType.BF16)

    # Declare per-layer KV and indexer StatePorts.
    for layer_id in range(start_layer, eff_end):
        g.state(
            f"layer.{layer_id}.kv_cache",
            (num_blocks, block_size, 1, cfg.kv_record_bytes),
            DType.FP8_E4M3,
        )
        if not cfg.skips_indexer(layer_id):
            g.state(
                f"layer.{layer_id}.index_k_cache",
                (num_blocks * block_size, cfg.index_head_dim),
                DType.FP8_E4M3,
            )
            g.state(
                f"layer.{layer_id}.index_k_scale",
                (num_blocks * block_size, 1),
                DType.FP32,
            )

    topk: Value | None = (
        g.input("in_topk_indices", (tokens, 1, cfg.index_topk), DType.INT32)
        if (start_layer > 0 and cfg.skips_indexer(start_layer))
        else None
    )
    for layer_id in range(start_layer, eff_end):
        has_idx = not cfg.skips_indexer(layer_id)
        hidden, residual, topk = emit_glm52_decoder_layer(
            g,
            cfg,
            layer_id=layer_id,
            tokens=tokens,
            num_blocks=num_blocks,
            block_size=block_size,
            hidden=hidden,
            residual=residual,
            q_seq_len=q_seq_len,
            kv_seq_len=kv_seq_len,
            block_tables=block_tables,
            slot_mapping=slot_mapping,
            mla_sin=mla_sin,
            mla_cos=mla_cos,
            index_positions=idx_pos,
            index_cos_sin=idx_cs,
            kv_state_name=f"layer.{layer_id}.kv_cache",
            idx_k_state_name=f"layer.{layer_id}.index_k_cache" if has_idx else None,
            idx_scale_state_name=f"layer.{layer_id}.index_k_scale" if has_idx else None,
            prev_topk=topk,
            run_attention=run_attention,
            use_fused_moe_ub=use_fused_moe_ub,
            batch_size=batch_size,
            capture_boundaries=capture_boundaries,
        )

    if eff_end < cfg.num_hidden_layers:
        g.output("out_hidden_states", hidden)
        assert residual is not None
        g.output("out_residual", residual)
        if cfg.skips_indexer(eff_end):
            assert topk is not None
            g.output("out_topk_indices", topk)
        if capture_boundaries:
            _promote_capture_boundaries(g)
        return g.finish()

    final_norm_w = g.weight("model.norm.weight", (cfg.hidden_size,), DType.BF16)
    assert residual is not None
    final_hidden, _final_res, _final_rstd = g.op(
        "add_rms_norm",
        (hidden, residual, final_norm_w),
        (
            ("final_hidden", (tokens, cfg.hidden_size), DType.BF16),
            ("final_residual", (tokens, cfg.hidden_size), DType.BF16),
            ("final_rstd", (tokens, 1), DType.FP32),
        ),
        attrs={"rms_eps": cfg.rms_norm_eps},
    )
    # Retained across target/MTP boundary as an explicit program output before lm_head consumes it.
    g.output("final_hidden", final_hidden)

    local_vocab = cfg.vocab_size // cfg.tp_size
    lm_w = g.weight("lm_head.weight", (local_vocab, cfg.hidden_size), DType.BF16)
    (logits,) = g.op("matmul_lmhead", (final_hidden, lm_w), (("logits_local", (tokens, local_vocab), DType.BF16),))
    if cfg.tp_size > 1 and not cfg.disable_communication:
        (logits,) = g.op(
            "all_gather",
            (logits,),
            (("logits", (tokens, cfg.vocab_size), DType.BF16),),
            attrs={"world_size": cfg.tp_size, "rank": cfg.tp_rank},
        )
    g.output("logits", logits)
    if capture_boundaries:
        _promote_capture_boundaries(g)
    return g.finish()
