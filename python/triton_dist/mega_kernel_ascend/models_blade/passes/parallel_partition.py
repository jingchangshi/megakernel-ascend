# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Generic TP/EP parallel partitioning pass over Tier-H StageGraphIR."""
from __future__ import annotations

from dataclasses import replace

from ..ir.graph import StageGraphIR
from ..ir.ops import (
    IR_COLLECTIVE,
    IR_LINEAR,
    IR_PAGED_SPARSE_LATENT_ATTN,
    IR_ROUTED_MOE,
    IR_SWIGLU_MLP,
)
from ..ir.verifier import IRVerifier


class ParallelPartitionPass:
    """Shard unsharded Tier-H modules to rank-local shapes and insert collectives."""

    name = "parallel_partition"

    def run(self, graph: StageGraphIR) -> StageGraphIR:
        IRVerifier.verify(graph)
        if graph.sharding_state == "rank_local":
            return graph

        spec = graph.execution_spec
        tp_size = int(spec.tp_size)
        ep_size = int(spec.ep_size)
        ep_rank = int(spec.ep_rank)

        out = graph.clone_empty(sharding_state="rank_local")
        out.param_init_order = list(graph.param_init_order)
        out.inactive_expert_groups = list(graph.inactive_expert_groups)

        for name, tensor in graph.tensors.items():
            out.tensors[name] = tensor
        out.inputs = dict(graph.inputs)

        # Map original tensor names -> partitioned/post-collective tensor names.
        remap: dict[str, str] = {}

        def resolve(tname: str) -> str:
            return remap.get(tname, tname)

        for node in graph.nodes:
            new_inputs = tuple(resolve(inp) for inp in node.inputs)
            attrs = dict(node.attrs)

            if node.op == IR_PAGED_SPARSE_LATENT_ATTN:
                total_heads = int(attrs["num_attention_heads"])
                if total_heads % tp_size:
                    raise ValueError(
                        f"num_attention_heads={total_heads} not divisible by tp_size={tp_size}"
                    )
                attrs["local_num_heads"] = total_heads // tp_size
                attrs["tp_size"] = tp_size
                out.add_node(
                    node.op,
                    new_inputs,
                    node.outputs,
                    attrs=attrs,
                    name=node.name,
                    provider=node.provider,
                    fusion_mode=node.fusion_mode,
                )
                if tp_size > 1 and not spec.disable_communication:
                    attn_out = node.outputs[0]
                    attn_t = out.tensors[attn_out]
                    reduced_name = out.fresh_name(f"{attn_out}_ar")
                    out.add_tensor(
                        reduced_name,
                        attn_t.shape,
                        attn_t.dtype,
                        role="activation",
                    )
                    out.add_node(
                        IR_COLLECTIVE,
                        (attn_out,),
                        (reduced_name,),
                        attrs={
                            "kind": "all_reduce",
                            "world_size": tp_size,
                            "rank": int(spec.tp_rank),
                            "prefix": attrs.get("prefix", ""),
                        },
                        name=f"{node.name}.all_reduce",
                    )
                    remap[attn_out] = reduced_name

            elif node.op == IR_SWIGLU_MLP:
                inter = int(attrs["intermediate_size"])
                if inter % tp_size:
                    raise ValueError(
                        f"intermediate_size={inter} not divisible by tp_size={tp_size}"
                    )
                attrs["local_intermediate_size"] = inter // tp_size
                attrs["tp_size"] = tp_size
                out.add_node(
                    node.op,
                    new_inputs,
                    node.outputs,
                    attrs=attrs,
                    name=node.name,
                    provider=node.provider,
                    fusion_mode=node.fusion_mode,
                )
                if tp_size > 1 and not spec.disable_communication:
                    mlp_out = node.outputs[0]
                    mlp_t = out.tensors[mlp_out]
                    reduced_name = out.fresh_name(f"{mlp_out}_ar")
                    out.add_tensor(
                        reduced_name,
                        mlp_t.shape,
                        mlp_t.dtype,
                        role="activation",
                    )
                    out.add_node(
                        IR_COLLECTIVE,
                        (mlp_out,),
                        (reduced_name,),
                        attrs={
                            "kind": "all_reduce",
                            "world_size": tp_size,
                            "rank": int(spec.tp_rank),
                            "prefix": attrs.get("prefix", ""),
                        },
                        name=f"{node.name}.all_reduce",
                    )
                    remap[mlp_out] = reduced_name

            elif node.op == IR_ROUTED_MOE:
                global_experts = int(attrs["n_routed_experts"])
                moe_inter = int(attrs["moe_intermediate_size"])
                if global_experts % ep_size:
                    raise ValueError(
                        f"n_routed_experts={global_experts} not divisible by ep_size={ep_size}"
                    )
                if moe_inter % tp_size:
                    raise ValueError(
                        f"moe_intermediate_size={moe_inter} not divisible by tp_size={tp_size}"
                    )
                attrs["local_experts"] = global_experts // ep_size
                attrs["local_moe_intermediate_size"] = moe_inter // tp_size
                attrs["tp_size"] = tp_size
                attrs["ep_size"] = ep_size
                attrs["ep_rank"] = ep_rank
                attrs["ep_comm"] = ep_size > 1
                out.add_node(
                    node.op,
                    new_inputs,
                    node.outputs,
                    attrs=attrs,
                    name=node.name,
                    provider=node.provider,
                    fusion_mode=node.fusion_mode,
                )
                if tp_size > 1 and not spec.disable_communication:
                    moe_out = node.outputs[0]
                    moe_t = out.tensors[moe_out]
                    reduced_name = out.fresh_name(f"{moe_out}_ar")
                    out.add_tensor(
                        reduced_name,
                        moe_t.shape,
                        moe_t.dtype,
                        role="activation",
                    )
                    out.add_node(
                        IR_COLLECTIVE,
                        (moe_out,),
                        (reduced_name,),
                        attrs={
                            "kind": "all_reduce",
                            "world_size": tp_size,
                            "rank": int(spec.tp_rank),
                            "prefix": attrs.get("prefix", ""),
                        },
                        name=f"{node.name}.all_reduce",
                    )
                    remap[moe_out] = reduced_name

            elif node.op == IR_LINEAR and attrs.get("parallel") == "colwise_gather":
                out_features = int(attrs["out_features"])
                if out_features % tp_size:
                    raise ValueError(
                        f"out_features={out_features} not divisible by tp_size={tp_size}"
                    )
                local_out_features = out_features // tp_size
                attrs["local_out_features"] = local_out_features
                attrs["tp_size"] = tp_size
                lin_out = node.outputs[0]
                lin_t = out.tensors[lin_out]
                local_shape = (*lin_t.shape[:-1], local_out_features)
                out.tensors[lin_out] = replace(lin_t, shape=local_shape)
                out.add_node(
                    node.op,
                    new_inputs,
                    node.outputs,
                    attrs=attrs,
                    name=node.name,
                    provider=node.provider,
                    fusion_mode=node.fusion_mode,
                )
                if tp_size > 1 and not spec.disable_communication:
                    gathered_name = out.fresh_name(f"{lin_out}_ag")
                    out.add_tensor(
                        gathered_name,
                        (*lin_t.shape[:-1], out_features),
                        lin_t.dtype,
                        role="activation",
                    )
                    out.add_node(
                        IR_COLLECTIVE,
                        (lin_out,),
                        (gathered_name,),
                        attrs={
                            "kind": "all_gather",
                            "world_size": tp_size,
                            "rank": int(spec.tp_rank),
                            "prefix": attrs.get("prefix", ""),
                        },
                        name=f"{node.name}.all_gather",
                    )
                    remap[lin_out] = gathered_name
            else:
                out.add_node(
                    node.op,
                    new_inputs,
                    node.outputs,
                    attrs=attrs,
                    name=node.name,
                    provider=node.provider,
                    fusion_mode=node.fusion_mode,
                )

        out.outputs = {k: resolve(v) for k, v in graph.outputs.items()}
        out.records = {k: resolve(v) for k, v in graph.records.items()}
        out.metadata["partitioned_tp_size"] = tp_size
        out.metadata["partitioned_ep_size"] = ep_size
        IRVerifier.verify(out)
        return out


__all__ = ["ParallelPartitionPass"]
