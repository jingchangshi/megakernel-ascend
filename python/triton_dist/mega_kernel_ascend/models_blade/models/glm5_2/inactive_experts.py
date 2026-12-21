"""GLM MoE operator contract for the skip-inactive callback.

Validate logical tensor ids before storage planning, whose address reuse can
otherwise make unrelated layers appear connected. The native driver checks
the callback's tile/dependency contract, without recognizing model operators.
"""
from triton_dist.mega_triton_kernel.core.op_graph import DType


# BlockRT checks the captured operator names, shared by TD and AscendC.
# UB workers own row or column blocks, not matching expert lanes.
_INDEPENDENT_MOE_OPS = frozenset({
    "tiled_grouped_matmul_gateup_swiglu_ub_w4a8",
    "tiled_grouped_matmul_finalize_ub_w4a8",
})


def has_independent_moe_tiles(graph):
    """Check the original capture before skip dependencies or storage are planned."""
    return any(node.op_type in _INDEPENDENT_MOE_OPS for node in graph._nodes)


def validate_inactive_expert_ops(builder, metadata):
    """Validate registration-ID groups against the original logical graph."""
    groups = metadata["inactive_expert_groups"]
    if not groups:
        return
    # configure_inactive_expert_dispatch() returns registration IDs. The public
    # build_opgraph() exports the execution program, where fusion renumbers ops.
    # Keep tensor identities and operator contracts from the captured graph.
    graph = builder._graph.export()
    descriptors = {tensor.id: tensor.desc for tensor in graph.tensors}
    for producer, up, down in groups:
        init_op, up_op, down_op = (graph.ops[i] for i in (producer, up, down))
        fused = up_op.type in (
            "tiled_grouped_matmul_gateup_swiglu_w4a8",
            "tiled_grouped_matmul_w4a8_swiglu_quant",
        )
        if (init_op.type not in ("moe_init_routing_v3", "moe_init_routing",
                                 "ascendc_moe_init_routing_v3")
                or (fused and down != up + 1)
                or (not fused and (down != up + 2 or up_op.type not in (
                    "tiled_grouped_matmul_down_w4a8",
                    "tiled_grouped_matmul_gateup_w4a8")))
                or down_op.type != "tiled_grouped_matmul_down_w4a8"):
            raise ValueError("unsupported native expert chain for skip callback")
        if not fused and graph.ops[up + 1].type not in (
                "ascendc_swiglu_group_quant", "swiglu_group_quant"):
            raise ValueError("skip callback requires expert-lane SwiGLU")
        if (len(up_op.inputs) < 7 or len(down_op.inputs) < 7 or len(init_op.outputs) < 2
                or up_op.inputs[0] != init_op.outputs[0]
                or up_op.inputs[3] != init_op.outputs[1]
                or down_op.inputs[2] != up_op.inputs[2]
                or down_op.inputs[5] != up_op.inputs[5]):
            raise ValueError("skip callback routing/GMM tensor bindings do not match")
        if not any(
            op.type in ("moe_sort_expertidx_and_token_count",
                        "ascendc_moe_sort_expertidx_and_token_count")
            and len(op.outputs) >= 4
            and op.outputs[2] == up_op.inputs[2]
            and op.outputs[3] == up_op.inputs[5]
            for op in graph.ops[:producer]
        ):
            raise ValueError("skip callback compact active list has no sort/count producer")
        weight = descriptors[up_op.inputs[1]]
        compact = descriptors[up_op.inputs[5]]
        experts = metadata["num_experts"]
        if (not weight.shape or weight.shape[0] != experts
                or compact.dtype != DType.I32 or len(compact.shape) != 1
                or compact.shape[0] < experts + 1):
            raise ValueError("skip callback expert count/compact-list descriptor mismatch")
        for op in range(up + 1, down + 1):
            previous, current = graph.ops[op - 1], graph.ops[op]
            output = 1 if fused and op == down else 0
            if (len(previous.outputs) <= output or not current.inputs
                    or previous.outputs[output] != current.inputs[0]):
                raise ValueError("skip callback expert chain IO mismatch")
