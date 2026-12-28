# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Backend IR emitter lowering verified Tier-L StageGraphIR onto BladeGraphBuilder."""
from __future__ import annotations

from typing import Any, Mapping, Optional

import torch

from ..ir.graph import StageGraphIR
from ..ir.ops import (
    BLADE_ABS,
    BLADE_ADD,
    BLADE_ADD_RMS_NORM,
    BLADE_ALLREDUCE,
    BLADE_ALL_GATHER,
    BLADE_ARG_MAX_V2,
    BLADE_CONCAT_D,
    BLADE_DYNAMIC_MX_QUANT,
    BLADE_DYNAMIC_QUANT_V2,
    BLADE_EQUAL_SCALAR_1D,
    BLADE_GATHER_V2,
    BLADE_GROUPED_MATMUL_FINALIZE_UB,
    BLADE_GROUPED_MATMUL_GATEUP_SWIGLU_QUANT,
    BLADE_GROUPED_MATMUL_GATEUP_SWIGLU_UB,
    BLADE_GROUPED_MATMUL_W4A8,
    BLADE_INDEXER_ROPE,
    BLADE_INDEX_3D,
    BLADE_INDEX_ROWS,
    BLADE_KV_QUANT_SPARSE_FLASH_ATTENTION,
    BLADE_LAYER_NORM_V4,
    BLADE_MATMUL,
    BLADE_MATMUL_COLMAJOR,
    BLADE_MATMUL_LMHEAD,
    BLADE_MATMUL_MXFP8,
    BLADE_MATMUL_MXFP8_COLMAJOR,
    BLADE_MATMUL_ROPE,
    BLADE_MATMUL_TRANSPOSE,
    BLADE_MATMUL_W4A8,
    BLADE_MOE_COMBINE,
    BLADE_MOE_DISPATCH,
    BLADE_MOE_FINALIZE_ROUTING_V2,
    BLADE_MOE_GATING_TOPK,
    BLADE_MOE_INIT_ROUTING_V3,
    BLADE_MOE_METADATA_EXCHANGE,
    BLADE_MOE_SORT_EXPERTIDX_AND_TOKEN_COUNT,
    BLADE_QUANT_LIGHTNING_INDEXER,
    BLADE_RMS_NORM,
    BLADE_RMS_NORM_DYNAMIC_MXFP8,
    BLADE_RMS_NORM_ROPE_SCATTER,
    BLADE_ROUTER_PROJECTION,
    BLADE_SCATTER_UPDATE,
    BLADE_SCATTER_UPDATE_SCALAR,
    BLADE_SELECT_V2,
    BLADE_SILU_MUL_UP,
    BLADE_SWIGLU,
    BLADE_SWIGLU_GROUP_QUANT,
    BLADE_ZEROS_LIKE,
    IR_RESHAPE,
    IR_VIEW,
)
from ..ir.verifier import IRVerifier
from ..providers.builder import BladeGraphBuilder
from ..tensor_meta import rows
from ..weights.binding_context import ShapeOnlyContext


class BladeIREmitter:
    """Emit a verified quantized Tier-L StageGraphIR onto a BladeGraphBuilder."""

    def emit(
        self,
        graph: StageGraphIR,
        builder: BladeGraphBuilder,
        ctx: ShapeOnlyContext,
        *,
        bound_inputs: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        """Materialize tensors and register all Tier-L ops on ``builder``."""
        IRVerifier.verify(graph)
        if graph.is_symbolic:
            raise ValueError(
                "BladeIREmitter requires concrete shapes; call graph.specialize_shapes(...) first"
            )
        if graph.sharding_state != "rank_local" or graph.quant_state != "quantized_abi":
            raise ValueError(
                "BladeIREmitter requires sharding_state='rank_local' and "
                f"quant_state='quantized_abi'; got ({graph.sharding_state!r}, {graph.quant_state!r})"
            )

        bound = dict(bound_inputs or {})
        env: dict[str, Any] = {}

        # Bind primary token input first so shape-only synthetic addresses
        # follow the exact input -> parameters -> batch-inputs order.
        primary_ports = [p for p in graph.inputs if p == "input_ids"]
        remaining_ports = [p for p in graph.inputs if p != "input_ids"]
        used_tensors = (
            {inp for node in graph.nodes for inp in node.inputs}
            | set(graph.outputs.values())
            | set(graph.records.values())
        )
        is_runtime_ctx = hasattr(ctx, "device")

        def _bind_port(port: str) -> None:
            tname = graph.inputs[port]
            ir_t = graph.tensors[tname]
            if port in bound:
                env[tname] = bound[port]
            elif tname in bound:
                env[tname] = bound[tname]
            elif is_runtime_ctx and tname not in used_tensors:
                return
            else:
                env[tname] = ctx.tensor(
                    ir_t.shape,
                    ir_t.dtype,
                    name=ir_t.name,
                    value=ir_t.init_value,
                    no_reuse=ir_t.no_reuse,
                )

        for port in primary_ports:
            _bind_port(port)

        # Materialize model parameters and init-phase constants in exact order.
        for tname in graph.param_init_order:
            ir_t = graph.tensors[tname]
            if ir_t.role == "parameter":
                env[tname] = ctx.parameter(ir_t.param_spec)
            else:
                env[tname] = ctx.tensor(
                    ir_t.shape,
                    ir_t.dtype,
                    name=ir_t.name,
                    value=ir_t.init_value,
                    no_reuse=ir_t.no_reuse,
                )

        for port in remaining_ports:
            _bind_port(port)

        # Index semantic records and live-out boundaries by producing tensor name.
        records_by_tensor: dict[str, list[str]] = {}
        for rec_name, tname in graph.records.items():
            records_by_tensor.setdefault(tname, []).append(rec_name)
        live_out_tensors = set(graph.outputs.values())
        retained_done: set[str] = set()
        recorded_done: set[str] = set()

        def _publish(tname: str, val: Any) -> None:
            env[tname] = val
            if tname in records_by_tensor:
                for rec_name in records_by_tensor[tname]:
                    if rec_name not in recorded_done:
                        ctx.record(rec_name, val)
                        recorded_done.add(rec_name)
            if tname in live_out_tensors and tname not in retained_done:
                ctx.retain_output(val)
                retained_done.add(tname)

        # Index inactive-expert groups by their terminal (down) IR node id.
        groups_by_down: dict[int, list[tuple[int, int, int]]] = {}
        for group in graph.inactive_expert_groups:
            groups_by_down.setdefault(group[2], []).append(group)

        # Track builder graph node index for each emitted IR node.
        node_to_builder_op: dict[int, int] = {}

        # Temporarily bind explicit ctx on builder if not already bound.
        had_ctx = hasattr(builder, "_context")
        prev_ctx = getattr(builder, "_context", None)
        builder._context = ctx
        try:
            for node in graph.nodes:
                self._emit_node(
                    graph,
                    node,
                    builder,
                    ctx,
                    env,
                    _publish,
                    node_to_builder_op,
                )
                if node.op_id in groups_by_down:
                    for p_id, u_id, d_id in groups_by_down[node.op_id]:
                        builder.register_inactive_expert_group(
                            node_to_builder_op[p_id],
                            node_to_builder_op[u_id],
                            node_to_builder_op[d_id],
                        )
        finally:
            if had_ctx:
                builder._context = prev_ctx
            elif hasattr(builder, "_context"):
                delattr(builder, "_context")

        # Ensure any output/record that pointed directly to an input/param is published.
        for rec_name, tname in graph.records.items():
            if rec_name not in recorded_done:
                ctx.record(rec_name, env[tname])
                recorded_done.add(rec_name)
        for tname in live_out_tensors:
            if tname not in retained_done:
                ctx.retain_output(env[tname])
                retained_done.add(tname)

        return {out_name: env[tname] for out_name, tname in graph.outputs.items()}

    def _alloc_comm(
        self,
        builder: BladeGraphBuilder,
        ctx: ShapeOnlyContext,
        nbytes: int,
        name: str,
    ) -> Any:
        if getattr(builder, "_memory_policy", "external") == "planned":
            from triton_dist.mega_triton_kernel.core.op_graph import MemoryPool
            device = getattr(ctx, "device", torch.device("cpu"))
            return builder._comm_tensor(
                None,
                name,
                MemoryPool.ShmemRecyclable,
                shape=(int(nbytes),),
                dtype=torch.uint8,
                device=device,
            )
        return ctx.tensor((int(nbytes),), torch.uint8, name=name, no_reuse=True)

    def _emit_node(
        self,
        graph: StageGraphIR,
        node,
        builder: BladeGraphBuilder,
        ctx: ShapeOnlyContext,
        env: dict[str, Any],
        publish,
        node_to_builder_op: dict[int, int],
    ) -> None:
        op = node.op
        attrs = node.attrs
        inps = [env[name] for name in node.inputs]
        outs = node.outputs

        if op == IR_VIEW:
            dst_t = graph.tensors[outs[0]]
            publish(outs[0], inps[0].view(dst_t.dtype))
            return
        if op == IR_RESHAPE:
            dst_t = graph.tensors[outs[0]]
            publish(outs[0], inps[0].reshape(dst_t.shape))
            return

        if op == BLADE_GATHER_V2:
            weight, indices = inps
            dst_t = graph.tensors[outs[0]]
            out = ctx.tensor(
                (indices.numel(), weight.shape[-1]),
                weight.dtype,
                name=attrs.get("out_name", dst_t.name),
            )
            builder.make_gather_v2(weight, indices, out)
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], out)
            return

        if op == BLADE_RMS_NORM:
            x, weight = inps
            y = builder.make_rms_norm(x, weight, float(attrs["eps"]))
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], y)
            return

        if op == BLADE_ADD_RMS_NORM:
            x, residual, weight = inps
            y = ctx.tensor(x.shape, x.dtype)
            r = ctx.tensor(x.shape, x.dtype)
            rstd = ctx.tensor((x.shape[0], 1), torch.float32)
            builder.make_add_rms_norm(x, residual, weight, y, r, rstd, rms_eps=float(attrs["eps"]))
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], y)
            if len(outs) > 1:
                publish(outs[1], r)
            if len(outs) > 2:
                publish(outs[2], rstd)
            return

        if op == BLADE_RMS_NORM_DYNAMIC_MXFP8:
            x, weight = inps
            y, scale = builder.make_rms_norm_dynamic_mxfp8(x, weight, float(attrs["eps"]))
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], y)
            publish(outs[1], scale)
            return

        if op == BLADE_RMS_NORM_ROPE_SCATTER:
            x, weight, sin_c, cos_c, cache, slots = inps
            res = builder.make_rms_norm_rope_scatter(
                x, weight, sin_c, cos_c, cache, slots, float(attrs["eps"]),
            )
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], res)
            return

        if op == BLADE_LAYER_NORM_V4:
            x, norm_shape, weight, bias = inps
            y, mean, rstd = builder.make_layer_norm_v4(
                x, norm_shape, weight, bias, float(attrs["eps"]),
            )
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], y)
            if len(outs) > 1:
                publish(outs[1], mean)
            if len(outs) > 2:
                publish(outs[2], rstd)
            return

        if op == BLADE_DYNAMIC_MX_QUANT:
            x = inps[0]
            if attrs.get("flatten_2d", False):
                x = x.reshape(rows(x), int(attrs["in_dim"]))
            y, scale = builder.make_dynamic_mx_quant(x)
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], y)
            publish(outs[1], scale)
            return

        if op == BLADE_DYNAMIC_QUANT_V2:
            x = inps[0]
            y, scale = builder.make_dynamic_quant_v2(x)
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], y)
            publish(outs[1], scale)
            return

        if op == BLADE_MATMUL:
            x, weight = inps
            in_dim = int(attrs["in_dim"])
            out_dim = int(attrs["out_dim"])
            flat = x.reshape(rows(x), in_dim)
            out = ctx.tensor((rows(x), out_dim), torch.bfloat16, name=attrs.get("out_name", ""))
            builder.make_matmul(flat, weight, out)
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], out)
            return

        if op == BLADE_MATMUL_COLMAJOR:
            x, weight = inps
            in_dim = int(attrs["in_dim"])
            out_dim = int(attrs["out_dim"])
            flat = x.reshape(rows(x), in_dim)
            out = ctx.tensor((rows(x), out_dim), torch.bfloat16, name=attrs.get("out_name", ""))
            builder.make_linear(flat, weight, out, tile_count=attrs.get("tile_count"))
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], out)
            return

        if op == BLADE_MATMUL_LMHEAD:
            x, weight = inps
            in_dim = int(attrs["in_dim"])
            out_dim = int(attrs["out_dim"])
            flat = x.reshape(rows(x), in_dim)
            out = ctx.tensor((rows(x), out_dim), torch.bfloat16, name=attrs.get("out_name", "lm_head.out"))
            builder.make_matmul_lmhead(flat, weight, out)
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], out)
            return

        if op in (BLADE_MATMUL_MXFP8, BLADE_MATMUL_MXFP8_COLMAJOR):
            x, weight, x_scale, weight_scale = inps
            in_dim = int(attrs["in_dim"])
            out_dim = int(attrs["out_dim"])
            trans_b = (op == BLADE_MATMUL_MXFP8_COLMAJOR)
            # Optional pre-reshape matching MxFp8Linear.__call__ when input wasn't pre-flattened
            if attrs.get("pre_flatten_x", True):
                flat = x.reshape(rows(x), in_dim)
            else:
                flat = x
            scale = x_scale.reshape(rows(x), -1)
            out_dtype = torch.bfloat16 if trans_b else torch.float32
            out = ctx.tensor((rows(x), out_dim), out_dtype, name=attrs.get("out_name", ""))
            if trans_b:
                builder.make_matmul_mxfp8_colmajor(
                    flat, weight, scale, weight_scale, out,
                    tile_count=attrs.get("tile_count"),
                )
            else:
                builder.make_matmul_mxfp8(flat, weight, scale, weight_scale, out)
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], out)
            return

        if op == BLADE_MATMUL_W4A8:
            x, weight, x_scale, weight_scale = inps
            in_dim = int(attrs["in_dim"])
            flat = x.reshape(rows(x), in_dim) if attrs.get("pre_flatten_x", True) else x
            out = builder.make_matmul_w4a8(flat, weight, x_scale, weight_scale)
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], out)
            return

        if op == BLADE_MATMUL_ROPE:
            q, w_kc, sin_c, cos_c = inps
            out = builder.make_matmul_rope(q, w_kc, sin_c, cos_c)
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], out)
            return

        if op == BLADE_MATMUL_TRANSPOSE:
            attn, w_vc = inps
            out = builder.make_matmul_transpose(attn, w_vc)
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], out)
            return

        if op == BLADE_ROUTER_PROJECTION:
            x, weight = inps
            out = builder.make_router_projection(x, weight)
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], out)
            return

        if op == BLADE_INDEXER_ROPE:
            positions, q, k, cos_sin = inps
            qo, ko = builder.make_indexer_rope(positions, q, k, cos_sin)
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], qo)
            publish(outs[1], ko)
            return

        if op == BLADE_SCATTER_UPDATE:
            data, indices, updates = inps
            res = builder.make_scatter_update(data, indices, updates)
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], res)
            return

        if op == BLADE_QUANT_LIGHTNING_INDEXER:
            q, key, weights, qs, ks, sq, sk, table = inps
            out = builder.make_quant_lightning_indexer(
                q, key, weights, qs, ks, sq, sk, table,
                int(attrs["topk"]), int(attrs["mode"]),
            )
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], out)
            return

        if op == BLADE_KV_QUANT_SPARSE_FLASH_ATTENTION:
            q, key, value, indices, table, sq, sk = inps
            out = builder.make_kv_quant_sparse_flash_attention(
                q, key, value, indices, table, sq, sk,
                float(attrs["scale"]), int(attrs["mode"]), int(attrs["rope_dim"]),
            )
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], out)
            return

        if op == BLADE_SWIGLU:
            x = inps[0]
            out = builder.make_swiglu(x)
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], out)
            return

        if op == BLADE_SILU_MUL_UP:
            x = inps[0]
            dst_t = graph.tensors[outs[0]]
            out = ctx.tensor(dst_t.shape, dst_t.dtype)
            builder.make_silu_mul_up(x, out)
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], out)
            return

        if op == BLADE_SWIGLU_GROUP_QUANT:
            if len(inps) == 1:
                y, scale, origin, ready = builder.make_swiglu_group_quant(inps[0])
            else:
                y, scale, origin, ready = builder.make_swiglu_group_quant(
                    inps[0], inps[1], inps[2],
                )
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], y)
            publish(outs[1], scale)
            publish(outs[2], origin)
            if len(outs) > 3:
                publish(outs[3], ready)
            return

        if op == BLADE_ADD:
            x, other = inps
            out = ctx.tensor(x.shape, x.dtype)
            builder.make_add(x, other, out)
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], out)
            return

        if op == BLADE_ABS:
            x = inps[0]
            out = ctx.tensor(x.shape, x.dtype)
            builder.make_abs(x, out)
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], out)
            return

        if op == BLADE_MOE_GATING_TOPK:
            logits, bias = inps
            scratch = ctx.tensor(logits.shape, torch.float32)
            weights, ids, out_scores = builder.make_moe_gating_topk(
                logits,
                bias,
                scratch,
                k=int(attrs["k"]),
                norm_type=int(attrs.get("norm_type", 1)),
                renorm=int(attrs.get("renorm", 0)),
                routed_scaling_factor=float(attrs.get("routed_scaling_factor", 1.0)),
            )
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], weights)
            publish(outs[1], ids)
            if len(outs) > 2:
                publish(outs[2], out_scores)
            return

        if op == BLADE_MOE_SORT_EXPERTIDX_AND_TOKEN_COUNT:
            # Allocate all 6 routing tensors upfront to match MoeInitRouting's exact order.
            x, expert_idx = inps
            num_experts = int(attrs["num_experts"])
            total = expert_idx.numel()
            aligned = (total + 7) // 8 * 8
            order = ctx.tensor((2 * aligned + 512,), torch.int32)
            inverse = ctx.tensor((total,), torch.int32)
            cumulative = ctx.tensor((num_experts,), torch.int64)
            active = ctx.tensor((num_experts + 1,), torch.int32)
            expanded = ctx.tensor((total, x.shape[1]), torch.float8_e4m3fn)
            scale = ctx.tensor((total, x.shape[1] // 64, 2), torch.uint8)
            from ..tiling.ops.moe_init_routing_v3 import validate_quantized_routing
            validate_quantized_routing(x, expert_idx, inverse, order, expanded, scale)
            builder.make_moe_sort_expertidx_and_token_count(
                expert_idx, order, inverse, cumulative, active,
            )
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], order)
            publish(outs[1], inverse)
            publish(outs[2], cumulative)
            publish(outs[3], active)
            # Pre-stash expanded/scale buffers for the paired moe_init_routing_v3 node.
            if len(outs) > 4:
                publish(outs[4], expanded)
            if len(outs) > 5:
                publish(outs[5], scale)
            return

        if op == BLADE_MOE_INIT_ROUTING_V3:
            x, expert_idx, inverse, order, expanded, scale = inps
            builder.make_moe_init_routing_v3(
                x, expert_idx, inverse, order, expanded, scale,
                num_experts=int(attrs["num_experts"]),
            )
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], expanded)
            publish(outs[1], scale)
            return

        if op == BLADE_MOE_METADATA_EXCHANGE:
            global_cumsum = inps[0]
            global_experts = int(attrs["global_expert_num"])
            ep_size = int(attrs["rank_size"])
            ep_rank = int(attrs["rank"])
            total = int(attrs["total_routed_rows"])
            hidden = int(attrs["hidden_size"])
            local_experts = global_experts // ep_size
            matrix = ctx.tensor((global_experts, ep_size), torch.int64)
            recv_x = ctx.tensor((total * ep_size, hidden), torch.float8_e4m3fn)
            recv_scale = ctx.tensor(
                (total * ep_size, hidden // 64, 2), torch.uint8,
            ).view(torch.float8_e8m0fnu)
            local_cumsum = ctx.tensor((local_experts,), torch.int64)
            local_active = ctx.tensor((local_experts + 1,), torch.int32)
            aligned_x = (total * hidden + 63) // 64 * 64
            scale_bytes = total * (hidden // 64) * 2
            combine_bytes = total * hidden * 2
            comm_bytes = 2048 + aligned_x + max(scale_bytes, combine_bytes)
            comm = self._alloc_comm(builder, ctx, comm_bytes, attrs.get("comm_name", "moe_ep_comm"))
            builder.make_moe_metadata_exchange(
                global_cumsum, matrix, comm,
                rank=ep_rank, rank_size=ep_size, global_expert_num=global_experts,
            )
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], matrix)
            publish(outs[1], comm)
            publish(outs[2], recv_x)
            publish(outs[3], recv_scale)
            publish(outs[4], local_cumsum)
            publish(outs[5], local_active)
            return

        if op == BLADE_MOE_DISPATCH:
            expanded_x, expanded_scale, matrix, comm, recv_x, recv_scale, local_cumsum, local_active = inps
            builder.make_moe_dispatch(
                expanded_x,
                expanded_scale.view(torch.float8_e8m0fnu),
                matrix,
                recv_x,
                recv_scale,
                local_cumsum,
                local_active,
                comm,
                rank=int(attrs["rank"]),
                rank_size=int(attrs["rank_size"]),
                global_expert_num=int(attrs["global_expert_num"]),
            )
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], recv_x)
            publish(outs[1], recv_scale)
            publish(outs[2], local_cumsum)
            publish(outs[3], local_active)
            return

        if op == BLADE_MOE_COMBINE:
            local_output, matrix, comm = inps
            ep_size = int(attrs["rank_size"])
            total = int(local_output.shape[0]) // ep_size
            returned = ctx.tensor((total, int(local_output.shape[1])), torch.bfloat16)
            builder.make_moe_combine(
                local_output, matrix, returned, comm,
                rank=int(attrs["rank"]),
                rank_size=ep_size,
                global_expert_num=int(attrs["global_expert_num"]),
            )
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], returned)
            return

        if op == BLADE_GROUPED_MATMUL_W4A8:
            x, weight, group_list, xs, ws, active, depend = inps
            y, ready = builder.make_grouped_matmul_w4a8(
                x, weight, group_list, xs, ws,
                active_experts=active,
                expert_depend=depend,
                expert_tile_count=attrs.get("expert_tile_count"),
            )
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], y)
            if len(outs) > 1:
                publish(outs[1], ready)
            return

        if op == BLADE_GROUPED_MATMUL_GATEUP_SWIGLU_QUANT:
            x, weight, group_list, xs, ws, active, depend = inps
            gate_up, y, scale, origin, ready = builder.make_grouped_matmul_gateup_swiglu_quant(
                x, weight, group_list, xs, ws, active, depend,
            )
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], gate_up)
            publish(outs[1], y)
            publish(outs[2], scale)
            publish(outs[3], origin)
            publish(outs[4], ready)
            return

        if op == BLADE_GROUPED_MATMUL_GATEUP_SWIGLU_UB:
            x, weight, group_list, xs, ws, active, depend = inps
            gate_up, y, scale, origin, ready = builder.make_grouped_matmul_gateup_swiglu_ub(
                x, weight, group_list, xs, ws, active, depend,
            )
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], gate_up)
            publish(outs[1], y)
            publish(outs[2], scale)
            publish(outs[3], origin)
            publish(outs[4], ready)
            return

        if op == BLADE_GROUPED_MATMUL_FINALIZE_UB:
            x, weight, group_list, xs, ws, active, depend, row_map, expert_ids, routing_weights = inps[:10]
            skip = inps[10] if len(inps) > 10 else None
            dump_inter = bool(getattr(ctx, "dump", False))
            down, y = builder.make_grouped_matmul_finalize_ub(
                x, weight, group_list, xs, ws, active, depend,
                row_map, expert_ids, routing_weights,
                skip=skip,
                routed_scale=float(attrs.get("routed_scale", 1.0)),
                dump_intermediates=dump_inter,
            )
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], down)
            publish(outs[1], y)
            return

        if op == BLADE_MOE_FINALIZE_ROUTING_V2:
            x, row_idx, expert_idx, scales = inps[:4]
            skip1 = inps[4] if len(inps) > 4 else None
            y = builder.make_moe_finalize_routing_v2(
                x, row_idx, expert_idx, scales,
                skip1=skip1,
                moe_scale=float(attrs.get("moe_scale", 1.0)),
            )
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], y)
            return

        if op == BLADE_ALLREDUCE:
            res = builder.make_allreduce(inps[0])
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], res)
            return

        if op == BLADE_ALL_GATHER:
            res = builder.make_all_gather(inps[0])
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], res)
            return

        if op == BLADE_EQUAL_SCALAR_1D:
            x = inps[0]
            dst_t = graph.tensors[outs[0]]
            out = ctx.tensor(dst_t.shape, dst_t.dtype)
            builder.make_equal_scalar_1d(x, out, scalar_value=int(attrs.get("scalar_value", 0)))
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], out)
            return

        if op == BLADE_ZEROS_LIKE:
            out = builder.make_zeros_like(inps[0])
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], out)
            return

        if op == BLADE_SELECT_V2:
            cond, first, second = inps
            out = ctx.tensor(first.shape, first.dtype)
            builder.make_select_v2(cond, first, second, out)
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], out)
            return

        if op == BLADE_CONCAT_D:
            x, other = inps
            dst_t = graph.tensors[outs[0]]
            out = ctx.tensor(dst_t.shape, dst_t.dtype)
            builder.make_concat_d(x, other, out)
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], out)
            return

        if op == BLADE_ARG_MAX_V2:
            logits = inps[0]
            dst_t = graph.tensors[outs[0]]
            out = ctx.tensor(dst_t.shape, dst_t.dtype)
            builder.make_arg_max_v2(logits, None, out)
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], out)
            return

        if op == BLADE_INDEX_ROWS:
            inc, sel = builder.make_index_rows(inps[0], inps[1])
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], inc)
            if len(outs) > 1:
                publish(outs[1], sel)
            return

        if op == BLADE_INDEX_3D:
            inc, sel = builder.make_index_3d(inps[0], inps[1])
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], inc)
            if len(outs) > 1:
                publish(outs[1], sel)
            return

        if op == BLADE_SCATTER_UPDATE_SCALAR:
            buf, token = inps
            res = builder.make_scatter_update_scalar(buf, int(attrs["step"]), token)
            node_to_builder_op[node.op_id] = len(builder._graph._nodes) - 1
            publish(outs[0], res)
            return

        raise NotImplementedError(f"BladeIREmitter does not support IR op: {op!r}")


__all__ = ["BladeIREmitter"]
