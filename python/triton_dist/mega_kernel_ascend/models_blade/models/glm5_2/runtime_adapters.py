"""Runtime providers for the fixed blockrt model ABI.

Provider methods allocate outputs and call native builders with unchanged
tensor storage. An incompatible layout, dtype or completion contract raises;
provider selection must not insert conversion or publication-copy nodes.
"""
from functools import wraps
import os
import torch
from .graph_builder import (
    ReferenceModelBuilder,
    moe_n_tiles_max_m,
    tensor,
    validate_moe_down_work_domain,
    validate_moe_gateup_work_domain,
)
from .tiling import Glm52TDGroupedMatmulW4A8Spec
from ...model_builder import ModelBuilder

# An explicit fused provider takes precedence over the component choices.
MOE_UB_COMPONENTS = {
    "grouped_matmul_gateup_swiglu_ub": ("grouped_matmul_gateup_swiglu_quant",),
    "grouped_matmul_finalize_ub": ("grouped_matmul_w4a8", "moe_finalize_routing_v2"),
}


ASCENDC_DEBUG_BACKENDS = dict.fromkeys((
    "gather_v2", "add_rms_norm", "matmul", "matmul_colmajor",
    "matmul_lmhead", "matmul_mxfp8", "matmul_mxfp8_colmajor", "matmul_f32_bf16", "matmul_w4a8",
    "silu_mul_up", "dynamic_mx_quant", "dynamic_quant_v2", "rms_norm_dynamic_mxfp8",
    "rms_norm_rope_scatter", "rms_norm", "layer_norm_v4", "matmul_rope",
    "matmul_transpose", "router_projection", "scatter_update", "indexer_rope",
    "moe_gating_topk", "moe_init_routing_v3", "moe_sort_expertidx_and_token_count",
    "moe_metadata_exchange", "moe_dispatch", "moe_combine",
    "grouped_matmul_w4a8", "grouped_matmul_gateup_swiglu_quant", "swiglu_group_quant",
    "moe_finalize_routing_v2", "quant_lightning_indexer", "kv_quant_sparse_flash_attention",
    "add", "abs", "equal_scalar_1d", "select_v2", "concat_d", "arg_max_v2",
    "index_rows", "index_3d", "zeros_like", "swiglu", "scatter_update_scalar", "allreduce", "all_gather",
    *MOE_UB_COMPONENTS,
), "ascendc")

# Operators whose TD kernel ABI does not match the model stay here and raise
# on explicit TD selection. index_3d is connected: the model selects the
# leading axis, so the adapter views [D, H, W] as one row and uses index.
TD_CONTRACT_DEFERRED = {}

def routed(op, *, compatible=None, pass_builder=False):
    def decorate(td_method):
        native = getattr(ReferenceModelBuilder, "make_" + op, None)
        @wraps(td_method)
        def call(self, *args, **kwargs):
            if self._disable_communication and op in ("allreduce", "all_gather"):
                # Bypass provider selection as well as the TD adapter body;
                # otherwise the auto AscendC route would still register a
                # communication node before make_* is entered.
                return args[0]
            use_reference = self.provider(op) == "ascendc"
            if self.provider_policy[op] == "auto" and compatible is not None:
                ok = compatible(self, *args, **kwargs) if pass_builder else compatible(*args, **kwargs)
                if not ok:
                    use_reference = True
            if use_reference:
                if native is None:
                    raise NotImplementedError(f"{op}: no AscendC provider registered")
                return native(self, *args, **kwargs)
            return td_method(self, *args, **kwargs)
        return call
    return decorate


def _kv_sparse_td_compatible(
        q, key, value, indices, table, seq_q, seq_k, scale, mode, rope_dim):
    """Check the model ABI before selecting the TD fused attention task.

    The TD task consumes a 4-D query and packed PA-BSND KV records.  GLM's
    public model boundary is 3-D and stores those records as FP8 bytes, so
    the adapter below reshapes the former and makes an equal-width int8 view
    of the latter.  No conversion is allowed here.
    """
    try:
        scale = float(scale)
        mode = int(mode)
        rope_dim = int(rope_dim)
    except (TypeError, ValueError):
        return False
    if (q.ndim != 3 or key.ndim != 4 or value.ndim != 4
            or indices.ndim != 3 or table.ndim != 2):
        return False
    if q.dtype not in (torch.float16, torch.bfloat16):
        return False
    if key.dtype not in (torch.int8, torch.float8_e4m3fn):
        return False
    if (value.dtype != key.dtype or key.shape[2:] != (1, 656)
            or value.data_ptr() != key.data_ptr()):
        return False
    if indices.dtype != torch.int32 or table.dtype != torch.int32:
        return False
    if seq_q.dtype != torch.int32 or seq_k.dtype != torch.int32:
        return False
    if q.shape[-1] != 576 or rope_dim != 64:
        return False
    if q.shape[0] <= 0 or q.shape[1] <= 0 or indices.shape[:2] != (q.shape[0], 1):
        return False
    batches = int(seq_q.numel())
    if batches <= 0 or q.shape[0] % batches:
        return False
    # The runtime keeps a capacity-sized physical cache while block_table
    # describes only the active logical prefix for this graph.  The TD tiling
    # uses block_table for PA_BSND capacity, so a padded physical allocation
    # is valid as long as it contains at least the active block span.
    if indices.shape[-1] <= 0 or key.shape[0] < batches * table.shape[1]:
        return False
    if key.shape[1] <= 0 or mode not in (0, 3) or scale < 0:
        return False
    return True


def _valid_expert_lanes(expert_tile_count, group_count: int) -> bool:
    return (
        expert_tile_count is None
        or (
            not isinstance(expert_tile_count, bool)
            and isinstance(expert_tile_count, int)
            and 0 < expert_tile_count <= group_count
        )
    )


def _grouped_matmul_w4a8_td_compatible(
        builder, x, weight, group_list, xs, ws, *, active_experts, expert_depend,
        expert_tile_count=None, is_routed_moe_down=False, token_count=None,
        work_domain=None, block_n=None, strict=False):
    if expert_depend is active_experts:
        expert_depend = group_list
    try:
        use_n_tiles, _, _ = builder._plan_down_expert_n_tiles(
            x, weight, xs, ws,
            is_routed_moe_down=is_routed_moe_down,
            token_count=token_count,
            work_domain=work_domain,
            block_n=block_n,
            strict=strict,
        )
    except ValueError:
        return False
    if use_n_tiles:
        return False
    return (x.ndim == 2 and weight.ndim == 5
            and expert_depend.dtype == torch.int64
            and expert_depend.shape == (weight.shape[0],)
            and _valid_expert_lanes(expert_tile_count, int(weight.shape[0])))


def _grouped_matmul_gateup_swiglu_quant_td_compatible(
        builder, x, weight, group_list, xs, ws, active_experts, expert_depend,
        expert_tile_count=None, token_count=None, work_domain=None, block_n=None,
        strict=False):
    del group_list, active_experts, expert_depend
    try:
        use_n_tiles, _, _, _ = builder._plan_gateup_expert_n_tiles(
            x, weight, xs, ws,
            expert_tile_count=expert_tile_count,
            token_count=token_count,
            work_domain=work_domain,
            block_n=block_n,
            strict=strict,
        )
    except ValueError:
        return False
    if use_n_tiles:
        return False
    return (x.ndim == 2 and weight.ndim == 5
            and _valid_expert_lanes(expert_tile_count, int(weight.shape[0])))


def _swiglu_group_quant_td_compatible(x, group_list=None, expert_depend=None):
    if (x.ndim != 2 or x.dtype != torch.bfloat16 or x.shape[1] % 128
            or min(x.shape) <= 0
            or not x.is_contiguous()):
        return False
    if group_list is None:
        return expert_depend is None
    return (group_list.ndim == 1 and group_list.dtype == torch.int64
             and group_list.numel() > 0 and expert_depend is not None
             and expert_depend.dtype == torch.int64
             and expert_depend.shape == group_list.shape
             and group_list.is_contiguous() and expert_depend.is_contiguous())


class RuntimeProviderBuilder(ReferenceModelBuilder):
    TD_ADAPTERS = frozenset(
        (
            "gather_v2",
            "add_rms_norm",
            "matmul",
            "matmul_colmajor",
            "matmul_lmhead",
            "matmul_mxfp8",
            "matmul_mxfp8_colmajor",
            "matmul_f32_bf16",
            "router_projection",
            "matmul_rope",
            "scatter_update",
            "silu_mul_up",
            "matmul_w4a8",
            "grouped_matmul_w4a8",
            "grouped_matmul_finalize_ub",
            "quant_lightning_indexer",
            "dynamic_mx_quant",
            "dynamic_quant_v2",
            "rms_norm_dynamic_mxfp8",
            "rms_norm_rope_scatter",
            "layer_norm_v4",
            "matmul_transpose",
            "indexer_rope",
            "kv_quant_sparse_flash_attention",
            "moe_sort_expertidx_and_token_count",
            "moe_init_routing_v3",
            "moe_finalize_routing_v2",
            "add",
            "abs",
            "select_v2",
            "concat_d",
            "arg_max_v2",
            "rms_norm",
            "swiglu",
            "moe_gating_topk",
            "equal_scalar_1d",
            "index_rows",
            "index_3d",
            "zeros_like",
            "swiglu_group_quant",
            "grouped_matmul_gateup_swiglu_quant",
            "scatter_update_scalar",
            "allreduce",
            "all_gather",
        )
    )

    def __init__(self, *args, op_backends=None, world_size=1, rank=0,
                 disable_communication=False, **kwargs):
        super().__init__(*args, world_size=world_size, rank=rank, **kwargs)
        self._disable_communication = bool(disable_communication)
        self.provider_policy = dict(ASCENDC_DEBUG_BACKENDS)
        self.provider_policy.update(op_backends or {})
        self._explicit_moe_ub = MOE_UB_COMPONENTS.keys() & (op_backends or {})
        unknown = set(self.provider_policy) - set(ASCENDC_DEBUG_BACKENDS)
        if unknown:
            raise ValueError(f"unknown model operators: {sorted(unknown)}")
        invalid = set(self.provider_policy.values()) - {"ascendc", "td", "auto"}
        if invalid:
            raise ValueError(f"invalid providers: {sorted(invalid)}")
        self.op_backends = self.provider_policy
        self._ROUTABLE_OPS = frozenset(self.provider_policy)
        self.set_tiling_spec("grouped_matmul_w4a8", Glm52TDGroupedMatmulW4A8Spec())

    def provider(self, op):
        value = self.provider_policy[op]
        if op in ASCENDC_MOE_UB:
            return "ascendc"
        if value == "auto":
            return "td" if op in self.TD_ADAPTERS else "ascendc"
        return value

    def provider_metadata(self, op):
        """Return provider selection without exposing route details to callers."""
        requested = self.provider_policy[op]
        actual = self.provider(op)
        fallback = requested != actual
        return dict(
            requested_provider=requested,
            provider=actual,
            fallback=fallback,
            fallback_reason="implementation_unavailable" if fallback else None,
        )

    def use_moe_ub(self, op):
        # An explicit UB route selects the fused entry and its provider fallback.
        # Otherwise preserve the existing controls on the unfused providers.
        return op in self._explicit_moe_ub or all(
            self.provider(name) == "ascendc" for name in MOE_UB_COMPONENTS[op]
        )

    def _backend(self, op, td_op=None, ascendc_op=None, *, td_compatible=True):
        del td_op, ascendc_op
        value = self.provider(op)
        if value == "td" and (not td_compatible or op not in self.TD_ADAPTERS):
            raise NotImplementedError(f"{op}: no compatible TD adapter for the reference ABI")
        return value

    @routed("gather_v2")
    def make_gather_v2(self, weight, indices, output=None, **kwargs):
        output = output if output is not None else tensor((indices.numel(), weight.shape[-1]), weight.dtype)
        ModelBuilder.make_gather_v2(self, weight, indices, output, **kwargs)
        return output

    @routed("dynamic_mx_quant")
    def make_dynamic_mx_quant(self, x, y=None, scale=None, **kwargs):
        if x.dtype != torch.bfloat16:
            raise NotImplementedError("dynamic_mx_quant TD input must be BF16")
        y = y if y is not None else tensor(x.shape, torch.float8_e4m3fn)
        scale = scale if scale is not None else tensor((x.shape[0], (x.shape[1]+63)//64, 2), torch.uint8)
        ModelBuilder.make_dynamic_mx_quant(self, x, y, scale, **kwargs)
        return y, scale

    @routed("dynamic_quant_v2")
    def make_dynamic_quant_v2(self, x, **kwargs):
        shape = x.shape
        source = x.reshape(-1, shape[-1])
        y = tensor(source.shape, torch.float8_e4m3fn)
        scale = tensor((source.shape[0],), torch.float32)
        offset = tensor(scale.shape, torch.float32)
        # Match Golden's dynamic_quant_v2 schema default (asymmetric). With
        # long KV, quantized Indexer scores decide which TopK rows survive.
        is_symmetrical = kwargs.pop("is_symmetrical", False)
        ModelBuilder.make_dynamic_quant_v2(
            self,
            source,
            y,
            scale,
            offset,
            is_symmetrical=is_symmetrical,
            **kwargs,
        )
        return y.reshape(shape), scale.reshape(shape[:-1])

    @routed("rms_norm_dynamic_mxfp8")
    def make_rms_norm_dynamic_mxfp8(self, x, weight, eps, **kwargs):
        y = tensor(x.shape, torch.float8_e4m3fn)
        scale = tensor((x.shape[0], (x.shape[1]+31)//32), torch.uint8)
        ModelBuilder.make_rms_norm_dynamic_mxfp8(self, x, weight, y, scale, epsilon=eps, **kwargs)
        return y, scale

    @routed("rms_norm")
    def make_rms_norm(self, x, weight, eps):
        output = tensor(x.shape, x.dtype)
        ModelBuilder.make_rms_norm(self, x, weight, output, rms_eps=eps)
        return output

    @routed("rms_norm_rope_scatter")
    def make_rms_norm_rope_scatter(self, x, weight, sin, cos, cache, slots, eps):
        if cache.ndim != 4:
            raise ValueError("model KV cache must contain packed PA_BSND records")
        # The upstream kernel now preserves the BF16 CastX/normalization
        # boundaries and interleaved RoPE. Keep the packed cache's original
        # descriptor and byte pitch; the output aliases the same storage.
        ModelBuilder.make_rms_norm_rope_scatter(
            self, x, weight, sin, cos, cache, slots.reshape(-1), cache,
            rms_eps=eps)
        return cache

    @routed("add_rms_norm")
    def make_add_rms_norm(self, *args, **kwargs):
        return ModelBuilder.make_add_rms_norm(self, *args, **kwargs)

    @routed("layer_norm_v4")
    def make_layer_norm_v4(self, x, normalized_shape, weight, bias, eps):
        y = tensor(x.shape, x.dtype)
        mean, rstd = (tensor((x.shape[0], 1), torch.float32) for _ in range(2))
        ModelBuilder.make_layer_norm_v4(self, x, normalized_shape, weight, bias, y, mean, rstd, epsilon=eps)
        return y, mean, rstd

    @routed("matmul")
    def make_matmul(self, *args, **kwargs):
        return ModelBuilder.make_matmul(self, *args, **kwargs)

    @routed("matmul_colmajor")
    def make_matmul_colmajor(self, x, weight, output=None, **kwargs):
        output = output if output is not None else tensor((x.shape[0], weight.shape[0]), torch.bfloat16)
        # Match MatmulLmHeadTilingFunc's default budget for unhinted NextN projections.
        if kwargs.get("tile_count") is None:
            kwargs["tile_count"] = 32
        ModelBuilder.make_matmul_colmajor(self, x, weight, output, **kwargs)
        return output

    def make_linear(self, *args, **kwargs):
        return self.make_matmul_colmajor(*args, **kwargs)

    @routed("matmul_lmhead")
    def make_matmul_lmhead(self, x, weight, output, **kwargs):
        return ModelBuilder.make_matmul_lmhead(self, x, weight, output, **kwargs)

    @routed("matmul_mxfp8")
    def make_matmul_mxfp8(self, x, weight, xs, ws, output, **kwargs):
        return ModelBuilder.make_matmul_mxfp8(
            self, x, weight, xs.reshape(x.shape[0], -1),
            ws.reshape(output.shape[1], -1),
            output, **kwargs)

    @routed("matmul_mxfp8_colmajor")
    def make_matmul_mxfp8_colmajor(self, x, weight, xs, ws, output, **kwargs):
        # Preserve the native worker budget when replacing this op with TLA.
        return ModelBuilder.make_matmul_mxfp8_colmajor(self, x, weight,
            xs.reshape(x.shape[0], -1), ws.reshape(output.shape[1], -1), output, **kwargs)

    @routed("matmul_f32_bf16")
    def make_matmul_f32_bf16(self, x, weight, output, **kwargs):
        return ModelBuilder.make_matmul_f32_bf16(self, x, weight, output, **kwargs)

    @routed("router_projection")
    def make_router_projection(self, x, weight):
        output = tensor((x.shape[0], weight.shape[0]), torch.float32)
        ModelBuilder.make_matmul_f32_bf16(self, x, weight, output)
        return output

    @routed("matmul_rope")
    def make_matmul_rope(self, x, weight, sin, cos, **kwargs):
        output = tensor((x.shape[0], weight.shape[0], weight.shape[2] + sin.shape[1]), torch.bfloat16)
        ModelBuilder.make_matmul_rope(self, x, weight, sin, cos, output, **kwargs)
        return output

    @routed("scatter_update")
    def make_scatter_update(self, data, indices, updates):
        # The reference ABI permits a scalar/flat update payload for a
        # one-column cache (dynamic quantization returns ``scale`` as
        # ``[rows]``), while the TD kernel contract is always row-major
        # ``[K, N]`` with indices ``[K, 1]``.  Preserve the storage aliases and
        # normalize only the metadata views; no copy or dtype conversion is
        # introduced.
        if data.ndim < 2:
            raise ValueError("scatter_update data must have at least two dimensions")
        width = 1
        for extent in data.shape[2:]:
            width *= int(extent)
        if not data.shape[2:]:
            width = int(data.shape[-1])
        if width <= 0 or updates.numel() % width:
            raise ValueError(
                "scatter_update updates do not contain an integral number of rows: "
                f"data={tuple(data.shape)}, updates={tuple(updates.shape)}")
        source = data.reshape(-1, width)
        row_indices = indices.reshape(-1, 1)
        row_updates = updates.reshape(-1, width)
        ModelBuilder.make_scatter_update(self, source, row_indices, row_updates)
        return data

    @routed("matmul_transpose")
    def make_matmul_transpose(self, x, weight, **kwargs):
        output = tensor((x.shape[0], weight.shape[0], weight.shape[-1]), x.dtype)
        ModelBuilder.make_matmul_transpose(self, x, weight, output, **kwargs)
        return output.reshape(x.shape[0], -1)

    @routed("kv_quant_sparse_flash_attention", compatible=_kv_sparse_td_compatible)
    def make_kv_quant_sparse_flash_attention(
            self, q, key, value, indices, table, seq_q, seq_k, scale, mode, rope_dim):
        if not _kv_sparse_td_compatible(
                q, key, value, indices, table, seq_q, seq_k, scale, mode, rope_dim):
            raise NotImplementedError(
                "TD kv_quant_sparse_flash_attention requires BF16/FP16 "
                "[tokens, heads, 576] query, packed 656-byte FP8/int8 PA-BSND "
                "KV, and INT32 indices/tables/sequence lengths; got "
                f"q={tuple(q.shape)}/{q.dtype}, key={tuple(key.shape)}/{key.dtype}, "
                f"value={tuple(value.shape)}/{value.dtype}, "
                f"indices={tuple(indices.shape)}/{indices.dtype}, "
                f"table={tuple(table.shape)}/{table.dtype}, "
                f"seq_q={tuple(seq_q.shape)}/{seq_q.dtype}, "
                f"seq_k={tuple(seq_k.shape)}/{seq_k.dtype}")

        tokens, heads, dim = map(int, q.shape)
        batches = int(seq_q.numel())
        q_seq = tokens // batches
        sparse_count = int(indices.shape[-1])
        query = q.reshape(batches, q_seq, heads, dim)
        # FP8 E4M3 and int8 have the same one-byte storage.  The TD task's
        # ABI uses int8 for packed records while its metadata selects E4M3;
        # this view preserves the original cache bytes and pointer.
        key_storage = key.view(torch.int8)
        sparse_indices = indices.reshape(batches, q_seq, 1, sparse_count)
        block_size = int(key.shape[1])
        output = tensor((batches, q_seq, heads, dim - int(rope_dim)), q.dtype)
        selected_k = tensor((batches, q_seq, sparse_count, dim), q.dtype)
        selected_v = tensor((batches, q_seq, sparse_count, dim - int(rope_dim)), q.dtype)
        scores = tensor((batches, q_seq, heads, sparse_count), torch.float32)
        probabilities = tensor(scores.shape, q.dtype)
        ModelBuilder.make_kv_quant_sparse_flash_attention(
            self, query, key_storage, sparse_indices, seq_k,
            selected_k, selected_v, scores, probabilities, output,
            scale_value=float(scale), sparse_mode=int(mode),
            key_dtype=("float8_e4m3fn"
                       if key.dtype == torch.float8_e4m3fn else "int8"),
            block_table=table,
            layout_kv="PA_BSND", block_size=block_size)
        return output.reshape(tokens, heads, dim - int(rope_dim))

    @routed("silu_mul_up")
    def make_silu_mul_up(self, x, output, **kwargs):
        return ModelBuilder.make_silu_mul_up(self, x, output, **kwargs)

    @routed("swiglu")
    def make_swiglu(self, x, **kwargs):
        output = tensor((*x.shape[:-1], x.shape[-1] // 2), x.dtype)
        ModelBuilder.make_swiglu(self, x, output, **kwargs)
        return output

    @routed("swiglu_group_quant", compatible=_swiglu_group_quant_td_compatible)
    def make_swiglu_group_quant(self, x, group_list=None, expert_depend=None):
        if not _swiglu_group_quant_td_compatible(x, group_list, expert_depend):
            raise NotImplementedError(
                "TD swiglu_group_quant requires BF16 [M, 2*N] with N divisible "
                "by 64; grouped calls also require INT64 [experts] cumulative "
                "counts and matching INT64 graph dependencies")
        width = x.shape[1] // 2
        grouped = group_list is not None
        if group_list is None:
            group_list = tensor((1,), torch.int64, value=x.shape[0])
            expert_depend = tensor((1,), torch.int64, value=1)
        y = tensor((x.shape[0], width), torch.float8_e4m3fn)
        scale = tensor((x.shape[0], width // 64, 2), torch.uint8)
        origin = tensor(y.shape, torch.bfloat16)
        ready = tensor(group_list.shape, torch.int64)
        lanes = (
            self._resolve_moe_expert_lanes(int(group_list.shape[0]))
            if grouped
            else min(int(x.shape[0]), int(group_list.shape[0]), 32)
        )
        ModelBuilder.make_swiglu_group_quant(
            self, x, y, scale, origin, group_list=group_list,
            expert_depend=expert_depend, expert=ready,
            expert_tile_count=lanes)
        return y, scale, origin, ready

    @routed("grouped_matmul_w4a8", compatible=_grouped_matmul_w4a8_td_compatible, pass_builder=True)
    def make_grouped_matmul_w4a8(self, x, weight, group_list, xs, ws, *,
                                 active_experts, expert_depend, expert_tile_count=None,
                                 is_routed_moe_down=False, token_count=None,
                                 work_domain=None, block_n=None, strict=False):
        use_n_tiles, _, _ = self._plan_down_expert_n_tiles(
            x, weight, xs, ws,
            is_routed_moe_down=is_routed_moe_down,
            token_count=token_count,
            work_domain=work_domain,
            block_n=block_n,
            strict=strict,
        )
        if use_n_tiles:
            raise NotImplementedError(
                "TD grouped_matmul_w4a8 does not support expert_n_tiles work domain"
            )
        if not _grouped_matmul_w4a8_td_compatible(
                self, x, weight, group_list, xs, ws, active_experts=active_experts,
                expert_depend=expert_depend, expert_tile_count=expert_tile_count,
                is_routed_moe_down=is_routed_moe_down, token_count=token_count,
                work_domain=work_domain, block_n=block_n, strict=strict):
            raise NotImplementedError(
                "TD grouped_matmul_w4a8 requires 2D X, 5D packed weights, "
                "INT64 [experts] producer dependencies and valid expert lane count")
        # Unfused gate/up receives the compact active list as its dependency.
        # It is already an input; use the same sort/count op's INT64 endpoints
        # for the graph-only dependency port required by the TD matmul ABI.
        if expert_depend is active_experts:
            expert_depend = group_list
        lanes = self._resolve_moe_expert_lanes(int(weight.shape[0]), explicit=expert_tile_count)
        y = tensor((x.shape[0], weight.shape[2] * 16), torch.bfloat16)
        ready = tensor((weight.shape[0],), torch.int64)
        ModelBuilder.make_grouped_matmul_w4a8(
            self, x, weight, group_list, xs, ws,
            active_experts, expert_depend, y, ready, expert_tile_count=lanes)
        return y, ready

    @routed("grouped_matmul_finalize_ub")
    def make_grouped_matmul_finalize_ub(self, x, weight, group_list, xs, ws,
                                       active_experts, expert_depend, row_map,
                                       expert_ids, routing_weights, *, skip=None, routed_scale=1.0,
                                       dump_intermediates=True):
        n = weight.shape[2] * 16
        down = tensor((x.shape[0], n), torch.bfloat16)
        y = tensor((routing_weights.shape[0], n), torch.bfloat16)
        if skip is None:
            skip = tensor((0, n), torch.bfloat16)
        self.make_grouped_matmul_finalize_ub_w4a8(
            x, weight, group_list, xs, ws, active_experts, expert_depend, row_map,
            expert_ids, routing_weights, skip, down, y, routed_scale=routed_scale,
            dump_intermediates=dump_intermediates)
        return down, y

    @routed("matmul_w4a8")
    def make_matmul_w4a8(self, x, weight, xs, ws):
        from .tiling import grouped_w4a8_logical_shape
        grouped_w4a8_logical_shape(x, weight)
        if int(weight.shape[0]) != 1:
            raise ValueError("dense W4A8 requires exactly one weight group")
        m, k = map(int, x.shape)
        n = int(weight.shape[2]) * 16
        y = tensor((m, n), torch.bfloat16)
        # Both entries consume the same Weight4BitnZ bytes. These aliases
        # change only the batch/scale descriptors, without copying the weight.
        ModelBuilder.make_batchmatmul(self, x.reshape(1, m, k), weight,
            xs.reshape(1, m, -1), ws.reshape(1, n, -1), y.reshape(1, m, n))
        return y

    @routed(
        "grouped_matmul_gateup_swiglu_quant",
        compatible=_grouped_matmul_gateup_swiglu_quant_td_compatible,
        pass_builder=True,
    )
    def make_grouped_matmul_gateup_swiglu_quant(
            self, x, weight, group_list, xs, ws, active_experts, expert_depend,
            expert_tile_count=None, token_count=None,
            work_domain=None, block_n=None, strict=False):
        use_n_tiles, _, _, _ = self._plan_gateup_expert_n_tiles(
            x, weight, xs, ws,
            expert_tile_count=expert_tile_count,
            token_count=token_count,
            work_domain=work_domain,
            block_n=block_n,
            strict=strict,
        )
        if use_n_tiles:
            raise NotImplementedError(
                "TD grouped_matmul_gateup_swiglu_quant does not support expert_n_tiles work domain"
            )
        if not _grouped_matmul_gateup_swiglu_quant_td_compatible(
                self, x, weight, group_list, xs, ws, active_experts, expert_depend,
                expert_tile_count=expert_tile_count, token_count=token_count,
                work_domain=work_domain, block_n=block_n, strict=strict):
            raise NotImplementedError(
                "TD grouped_matmul_gateup_swiglu_quant requires 2D X, 5D packed weights, "
                "and valid expert lane count"
            )
        width = int(weight.shape[2]) * 16
        gate_up = tensor((x.shape[0], width), torch.bfloat16)
        y = tensor((x.shape[0], width // 2), torch.float8_e4m3fn)
        scale = tensor((x.shape[0], (width // 2 + 63) // 64, 2), torch.uint8)
        origin = tensor(y.shape, torch.bfloat16)
        # Both kernels use this port only for graph ordering. The ordinary
        # callback pairs each TD expert lane with the same native down lane;
        # ordinary dispatch conservatively waits for every TD worker.
        ready = tensor((int(weight.shape[0]),), torch.int64)
        lanes = self._resolve_moe_expert_lanes(int(weight.shape[0]), explicit=expert_tile_count)
        ModelBuilder.make_grouped_matmul_w4a8_swiglu_quant(
            self, x, weight, group_list, xs, ws, active_experts, expert_depend,
            gate_up, y, scale, origin, ready, expert_tile_count=lanes)
        return gate_up, y, scale, origin, ready

    @routed("quant_lightning_indexer")
    def make_quant_lightning_indexer(self, q, key, weights, qs, ks, sq, sk, table, topk, mode):
        tokens, heads, dim = q.shape
        batches = sq.numel()
        query = q.reshape(batches, -1, heads, dim)
        y = tensor((batches, tokens // batches, 1, int(topk)), torch.int32)
        ModelBuilder.make_quant_lightning_indexer(
            self,
            query,
            key,
            weights.reshape(batches, -1, heads),
            qs.reshape(batches, -1, heads),
            ks,
            sq,
            sk,
            table,
            y,
            sparse_count=int(topk),
            sparse_mode=int(mode),
            key_layout="PA_BSND",
        )
        return y.reshape(tokens, 1, int(topk))

    @routed("indexer_rope")
    def make_indexer_rope(self, positions, query, key, cache):
        qo, ko = tensor(query.shape, query.dtype), tensor(key.shape, key.dtype)
        ModelBuilder.make_indexer_rope(self, positions, query, key, cache, qo, ko)
        return qo, ko

    @routed("add")
    def make_add(self, *args, **kwargs):
        return ModelBuilder.make_add(self, *args, **kwargs)

    @routed("abs")
    def make_abs(self, x, output, **kwargs):
        ModelBuilder.make_abs(self, x, output, **kwargs)
        return output

    @routed("moe_sort_expertidx_and_token_count")
    def make_moe_sort_expertidx_and_token_count(self, *args, **kwargs):
        return ModelBuilder.make_moe_sort_expertidx_and_token_count(self, *args, **kwargs)

    @routed("moe_init_routing_v3")
    def make_moe_init_routing_v3(
        self, x, expert_idx, expanded_row_idx, sort_expert_and_token_count,
        expanded_x, expanded_scale, **kwargs,
    ):
        kwargs.pop("num_experts", None)
        return ModelBuilder.make_moe_init_routing_v3(
            self, x, expert_idx, expanded_row_idx, sort_expert_and_token_count,
            expanded_x, expanded_scale, **kwargs)

    @routed("moe_gating_topk")
    def make_moe_gating_topk(self, logits, bias, scratch, **kwargs):
        from ...tiling.ops.moe_gating_topk import validate_gating

        del scratch
        kwargs.setdefault("norm_type", 1)
        kwargs.setdefault("routed_scaling_factor", 1.0)
        if logits.dtype != torch.float32:
            raise ValueError("model gating logits must be FP32")
        k = int(kwargs.pop("k", 8))
        weights = tensor((logits.shape[0], k), logits.dtype)
        ids = tensor(weights.shape, torch.int32)
        scores = tensor(logits.shape, logits.dtype)
        attrs = validate_gating(logits, bias, weights, ids, scores, k=k, **kwargs)
        groups = attrs["group_count"]
        stride = ((logits.shape[1] // groups + 127) // 128) * 128
        shape = (logits.shape[0], groups, stride)
        prepared = [tensor(shape, torch.float32)]
        if bias is not None:
            prepared.append(tensor(shape, torch.float32))
        ModelBuilder.make_moe_gating_topk(
            self,
            logits,
            weights,
            ids,
            k=k,
            bias=bias,
            out=scores if attrs["out_mode"] else None,
            prepared=prepared,
            round_bf16_io=True,
            **kwargs,
        )
        return weights, ids, scores

    @routed("moe_finalize_routing_v2")
    def make_moe_finalize_routing_v2(self, x, rows, ids, scales, *, skip1=None, **kwargs):
        # Expert IDs are used only by the bias branch, which GLM does not use.
        # TD rejects expert_for_source_row without bias; K comes from scales.
        del ids
        y = tensor((scales.shape[0], x.shape[1]), x.dtype)
        ModelBuilder.make_moe_finalize_routing_v2(self, x, rows, y, skip1=skip1,
            scales=scales, round_routed_before_skip=True,
            skip1_placeholder=tensor((1, x.shape[1]), x.dtype),
            skip2_placeholder=tensor((1, x.shape[1]), x.dtype),
            bias_placeholder=tensor((1, x.shape[1]), x.dtype),
            expert_placeholder=tensor((scales.shape[0], 1), torch.int32),
            **kwargs)
        return y

    @routed("select_v2")
    def make_select_v2(self, *args):
        return ModelBuilder.make_select_v2(self, *args)

    @routed("concat_d")
    def make_concat_d(self, *args):
        return ModelBuilder.make_concat_d(self, *args)

    @routed("arg_max_v2")
    def make_arg_max_v2(self, *args):
        return ModelBuilder.make_arg_max_v2(self, *args)

    @routed("equal_scalar_1d")
    def make_equal_scalar_1d(self, x, output, *, scalar_value=0):
        if x.dtype not in (torch.int32, torch.int64):
            raise NotImplementedError("TD equal requires INT32 or INT64 values")
        return ModelBuilder.make_equal_scalar_1d(self, x, output, scalar_value=scalar_value)

    @routed("zeros_like", compatible=lambda x, output=None:
            x.ndim == 2 and x.dtype in (torch.int32, torch.bfloat16))
    def make_zeros_like(self, x, output=None):
        if x.dtype not in (torch.int32, torch.bfloat16):
            raise NotImplementedError(
                "direct TD zeros_like requires INT32 or BF16")
        output = output if output is not None else tensor(x.shape, x.dtype)
        ModelBuilder.make_zeros_like(self, x, output)
        return output

    def _td_index_rows(self, x, indices):
        if x.dtype not in (torch.bfloat16, torch.int32, torch.int64):
            raise NotImplementedError("TD index data must be BF16, INT32 or INT64")
        shape = (indices.numel(),) + tuple(x.shape[1:])
        selected = tensor(shape, x.dtype)
        integer = x.dtype in (torch.int32, torch.int64)
        incremented = tensor(shape, x.dtype) if integer else selected
        ModelBuilder.make_index(self, x, indices, incremented,
            selected if integer else None)
        return incremented, selected

    @routed("index_rows", compatible=lambda x, indices:
            x.ndim == 2 and x.dtype in (torch.bfloat16, torch.int32, torch.int64))
    def make_index_rows(self, x, indices):
        if x.ndim == 3:
            return self.make_index_3d(x, indices)
        if x.ndim != 2:
            raise NotImplementedError("direct TD index_rows requires a 2-D source")
        return self._td_index_rows(x, indices)

    @routed(
        "index_3d",
        compatible=lambda x, indices: x.ndim == 3
        and indices.ndim == 1
        and x.dtype in (torch.bfloat16, torch.int32),
    )
    def make_index_3d(self, x, indices):
        """Select the leading axis, matching the model index_3d contract.

        The two-index TD kernel gathers ``x[idx0, idx1, :]``. MTP instead
        needs ``y[m] = x[indices[m]]`` over ``[D, H, W]``. Viewing the tail
        as one row uses the one-index kernel without a conversion node.
        """
        if x.ndim != 3 or indices.ndim != 1:
            raise NotImplementedError(
                "TD index_3d requires x[D, H, W] and a 1-D leading-axis index"
            )
        if x.dtype not in (torch.bfloat16, torch.int32):
            raise NotImplementedError("TD index_3d data must be BF16 or INT32")
        depth, height, width = x.shape
        rows = indices.numel()
        selected = tensor((rows, height, width), x.dtype)
        integer = x.dtype == torch.int32
        incremented = tensor((rows, height, width), x.dtype) if integer else selected
        ModelBuilder.make_index(
            self,
            x.reshape(depth, height * width),
            indices,
            incremented.reshape(rows, height * width),
            selected.reshape(rows, height * width) if integer else None,
        )
        return incremented, selected

    @routed("scatter_update_scalar")
    def make_scatter_update_scalar(self, buffer, step, token):
        ModelBuilder.make_scatter_update_scalar(self, buffer, token, buffer, index=step)
        return buffer

    @routed("allreduce")
    def make_allreduce(self, x):
        if self._world_size == 1:
            return x
        self._validate_collective(x)
        if x.dtype != torch.bfloat16:
            raise NotImplementedError("TD allreduce currently supports BF16 only")
        output = tensor(x.shape, x.dtype)
        if self._memory_policy != "planned":
            raise ValueError("executable GLM5.2 TD collectives require planned memory")
        ModelBuilder.make_allreduce(self, x, output)
        return output

    @routed("all_gather")
    def make_all_gather(self, x):
        if self._world_size == 1:
            return x
        self._validate_collective(x)
        m, n = x.shape
        if self._memory_policy != "planned":
            raise ValueError("executable GLM5.2 TD collectives require planned memory")
        # Peer-major tiling with replication: tilecnt = world_size * reps. Each
        # peer keeps its own group of tiles serving output column window
        # [pe*N:(pe+1)*N]; the group splits that peer's row blocks so the copy
        # work of one peer spans reps AIVs instead of one. This matches the
        # AscendC reference kernel's one-tile-per-peer geometry at reps=1 while
        # filling the resident budget when the shard is tall enough.
        output = tensor((m, self._world_size*n), x.dtype)
        ModelBuilder.make_all_gather(self, x, output)
        return output

def _unavailable(op):
    @routed(op)
    def call(self, *args, **kwargs):
        if op in TD_CONTRACT_DEFERRED:
            raise NotImplementedError(f"{op}: TD integration deferred; {TD_CONTRACT_DEFERRED[op]}")
        raise NotImplementedError(f"{op}: no TD adapter compatible with the reference contract")
    return call

ASCENDC_MOE_UB = MOE_UB_COMPONENTS.keys() - RuntimeProviderBuilder.TD_ADAPTERS

for _op in set(ASCENDC_DEBUG_BACKENDS) - RuntimeProviderBuilder.TD_ADAPTERS:
    setattr(RuntimeProviderBuilder, "make_" + _op, _unavailable(_op))

__all__ = ["ASCENDC_DEBUG_BACKENDS", "RuntimeProviderBuilder"]
