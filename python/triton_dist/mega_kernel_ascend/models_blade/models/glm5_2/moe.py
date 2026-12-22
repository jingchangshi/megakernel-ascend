# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Mixture-of-experts graph wrappers, routing and checkpoint parameter binding."""
from __future__ import annotations

import torch
import os

from .activation import SwigluGroupQuant
from .communicator import AllReduce
from .elementwise import Abs
from .graph_builder import ShapeTensor, ReferenceModelBuilder, tensor
from .linear import Linear, mlp_projection
from .context import current_context, parameter, record
from .overrides import layer_override, use_override


class MoeInitRouting:
    """Token expansion wrapper."""

    def __init__(self, builder: ReferenceModelBuilder, num_experts: int = 256):
        self.builder, self.num_experts = builder, int(num_experts)

    def __call__(self, x: ShapeTensor, expert_idx: ShapeTensor):
        """Compose sort/count and v3, returning the six tensors used by MoE."""
        from ...tiling.ops.moe_init_routing_v3 import validate_quantized_routing

        if self.num_experts != 256:
            raise ValueError("quantized model routing requires 256 experts")
        if x.ndim != 2:
            raise ValueError("quantized model routing requires x [T,H]")
        total = expert_idx.numel()
        aligned = (total + 7) // 8 * 8
        order = tensor((2 * aligned + 512,), torch.int32)
        inverse = tensor((total,), torch.int32)
        cumulative = tensor((self.num_experts,), torch.int64)
        active = tensor((self.num_experts + 1,), torch.int32)
        expanded = tensor((total, x.shape[1]), torch.float8_e4m3fn)
        scale = tensor((total, x.shape[1] // 64, 2), torch.uint8)
        validate_quantized_routing(x, expert_idx, inverse, order, expanded, scale)
        self.builder.make_moe_sort_expertidx_and_token_count(expert_idx, order, inverse, cumulative, active)
        self.builder.make_moe_init_routing_v3(x, expert_idx, inverse, order, expanded, scale,
                                               num_experts=self.num_experts)
        return expanded, inverse, cumulative, scale, active, active


class MoeEPCommunication:
    """Coarse EP metadata/dispatch/combine around local expert computation.

    ``ep_size == 1`` never constructs this class, so the ordinary routing path
    keeps its exact op set and callback. EP requires TP1 and one shared
    symmetric stage slot, matching the vendor protocol.
    """

    def __init__(self, builder: ReferenceModelBuilder, *, global_experts: int,
                 ep_size: int, ep_rank: int, prefix: str = ""):
        self.builder = builder
        self.global_experts = int(global_experts)
        self.ep_size = int(ep_size)
        self.ep_rank = int(ep_rank)
        self.prefix = prefix
        if not 1 <= self.ep_size <= 8:
            raise ValueError("EP rank_size must be in [1, 8]")
        if self.global_experts % self.ep_size:
            raise ValueError("routed experts must divide EP size")
        if not 0 <= self.ep_rank < self.ep_size:
            raise ValueError("EP rank is outside the group")
        self._matrix = None
        self._comm = None

    @staticmethod
    def _comm_bytes(send_rows: int, hidden: int, ep_size: int) -> int:
        aligned_x = (send_rows * hidden + 63) // 64 * 64
        scale_bytes = send_rows * (hidden // 64) * 2
        combine_bytes = send_rows * hidden * 2
        return 2048 + aligned_x + max(scale_bytes, combine_bytes)

    def _allocate_comm(self, nbytes: int):
        """Allocate the vendor EP stage on the shared symmetric heap when planned."""
        name = (self.prefix + ".ep_comm") if self.prefix else "moe_ep_comm"
        if getattr(self.builder, "_memory_policy", "external") == "planned":
            from triton_dist.mega_triton_kernel.core.op_graph import MemoryPool
            context = getattr(self.builder, "context", None)
            device = getattr(context, "device", torch.device("cpu"))
            return self.builder._comm_tensor(
                None, name, MemoryPool.ShmemRecyclable,
                shape=(int(nbytes),), dtype=torch.uint8, device=device)
        return tensor((int(nbytes),), torch.uint8, name=name, no_reuse=True)

    def __call__(self, expanded_x, expanded_scale, global_cumsum):
        total, hidden = int(expanded_x.shape[0]), int(expanded_x.shape[1])
        local_experts = self.global_experts // self.ep_size
        matrix = tensor((self.global_experts, self.ep_size), torch.int64)
        recv_x = tensor((total * self.ep_size, hidden), torch.float8_e4m3fn)
        recv_scale = tensor((total * self.ep_size, hidden // 64, 2),
                            torch.uint8).view(torch.float8_e8m0fnu)
        local_cumsum = tensor((local_experts,), torch.int64)
        local_active = tensor((local_experts + 1,), torch.int32)
        comm = self._allocate_comm(self._comm_bytes(total, hidden, self.ep_size))
        self.builder.make_moe_metadata_exchange(
            global_cumsum, matrix, comm,
            rank=self.ep_rank, rank_size=self.ep_size,
            global_expert_num=self.global_experts)
        self.builder.make_moe_dispatch(
            expanded_x, expanded_scale.view(torch.float8_e8m0fnu), matrix,
            recv_x, recv_scale, local_cumsum, local_active, comm,
            rank=self.ep_rank, rank_size=self.ep_size,
            global_expert_num=self.global_experts)
        self._matrix, self._comm = matrix, comm
        return recv_x, recv_scale, local_cumsum, local_active, matrix

    def combine(self, local_output, matrix):
        if self._comm is None or self._matrix is not matrix:
            raise RuntimeError("EP combine requires the matching dispatch stage")
        total = int(local_output.shape[0]) // self.ep_size
        returned = tensor((total, int(local_output.shape[1])), torch.bfloat16)
        self.builder.make_moe_combine(
            local_output, matrix, returned, self._comm,
            rank=self.ep_rank, rank_size=self.ep_size,
            global_expert_num=self.global_experts)
        return returned


class MoeGating:
    """Router projection and top-k selection wrapper."""

    def __init__(self, builder: ReferenceModelBuilder, hidden_size: int,
                 num_experts: int, topk: int = 8, *, prefix="",
                 scoring_func="sigmoid", norm_topk_prob=True):
        self.builder, self.hidden_size = builder, int(hidden_size)
        self.num_experts, self.topk = int(num_experts), int(topk)
        self.prefix = prefix
        if scoring_func != "sigmoid" or not norm_topk_prob:
            raise NotImplementedError(
                "GLM Golden gating requires sigmoid with normalized top-k weights")
        self.norm_type = 1
        # The reference decoder uses MoeGating(dtype=BF16), not the separate
        # GateLinear helper. Its native projection accumulates to FP32.
        self.weight = parameter(f"{prefix}.weight", (num_experts, hidden_size), torch.bfloat16)
        self.bias = parameter(f"{prefix}.e_score_correction_bias", (num_experts,), torch.float32)

    def __call__(self, x: ShapeTensor, *, router_logits_override=None):
        """Register router projection followed by top-k routing."""
        logits = record(f"{self.prefix}.logits", self.builder.make_router_projection(x, self.weight))
        logits = use_override("moe_router_logits", logits, router_logits_override)
        result = self.builder.make_moe_gating_topk(
            logits, self.bias, tensor(logits.shape, torch.float32), k=self.topk,
            norm_type=self.norm_type, renorm=0, routed_scaling_factor=1.0)
        # AscendC norm_type=1 always renormalizes, including with renorm=0.
        # FinalizeRouting applies args.routed_scaling_factor after BF16
        # materialization; applying it in gating as well would scale twice.
        record(f"{self.prefix}.topk_weights", result[0])
        record(f"{self.prefix}.expert_ids", result[1])
        return result


class MoeFinalizeRouting:
    """Token combine wrapper."""

    def __init__(self, builder: ReferenceModelBuilder, *, moe_scale=2.5):
        self.builder = builder
        self.moe_scale = moe_scale

    def __call__(self, x, row_idx, expert_idx, scales, *, skip1=None):
        """Register token combine and return restored rows."""
        return self.builder.make_moe_finalize_routing_v2(
            x, row_idx, expert_idx, scales, skip1=skip1, moe_scale=self.moe_scale)


class Glm52MoESharedExpert:
    """Shared quantized expert branch."""

    def __init__(self, builder: ReferenceModelBuilder, args, *, prefix=""):
        self.builder, self.args = builder, args
        self.prefix = prefix
        width = args.n_shared_experts * args.moe_intermediate_size // args.tp_size
        self.up_proj = mlp_projection(builder, args, f"{prefix}.gate_up_proj", args.hidden_size, 2 * width,
                                      total_tiles=4)
        self.down_proj = mlp_projection(builder, args, f"{prefix}.down_proj", width, args.hidden_size,
                                        total_tiles=32)

    def __call__(self, x: ShapeTensor, *, gate_up_override=None, swiglu_override=None):
        """Build the shared expert activation path."""
        fused = self.up_proj(x)
        record(f"{self.prefix}.gate_up", fused)
        fused = use_override("moe_shared_gate_up_output", fused, gate_up_override)
        if isinstance(self.down_proj, Linear):
            output = self.builder.make_swiglu(fused)
            record(f"{self.prefix}.swiglu", output)
            output = use_override("moe_shared_swiglu_output", output, swiglu_override)
            return record(f"{self.prefix}.output", self.down_proj(output))
        quantized, scale, origin, _ = self.builder.make_swiglu_group_quant(fused)
        record(f"{self.prefix}.swiglu", origin)
        origin = use_override("moe_shared_swiglu_output", origin, swiglu_override)
        if swiglu_override is not None:
            quantized, scale = self.builder.make_dynamic_mx_quant(origin)
        return record(f"{self.prefix}.output", self.down_proj(quantized, scale))


class Glm52MoEExpert:
    """Routed grouped expert branch."""

    def __init__(self, builder: ReferenceModelBuilder, args, *, prefix=""):
        self.builder, self.args = builder, args
        self.ep_size = int(getattr(args, "ep_size", 1))
        self.ep_rank = int(getattr(args, "ep_rank", 0))
        self.global_experts = int(args.n_routed_experts)
        self.local_experts = self.global_experts // self.ep_size
        groups = self.local_experts
        hidden = int(args.hidden_size)
        intermediate = int(args.moe_intermediate_size // args.tp_size)
        self.prefix = prefix
        if hidden % 64 or intermediate % 64:
            raise ValueError(
                "GLM5.2 grouped W4A8 metadata requires hidden and expert "
                "dimensions aligned to the native 64-element layout")
        self.up_proj = parameter(f"{prefix}.up_proj.weight",
            (groups, hidden // 64, (2 * intermediate) // 16, 16, 32),
            torch.uint8, layout="reference_w4")
        self.up_scale = parameter(f"{prefix}.up_proj.weight_scale",
            (groups, 2 * intermediate, (hidden + 63) // 64, 2),
            torch.uint8, layout="mxscale")
        self.down_proj = parameter(f"{prefix}.down_proj.weight",
            (groups, intermediate // 64, hidden // 16, 16, 32),
            torch.uint8, layout="reference_w4")
        self.down_scale = parameter(f"{prefix}.down_proj.weight_scale",
            (groups, hidden, (intermediate + 63) // 64, 2),
            torch.uint8, layout="mxscale")
        self.up_proj_local = self.up_proj
        self.up_scale_local = self.up_scale
        self.down_proj_local = self.down_proj
        self.down_scale_local = self.down_scale
        self.init_routing = MoeInitRouting(builder, args.n_routed_experts)
        self.activ = SwigluGroupQuant(builder, -1, args.num_experts_per_tok)
        self.finalize_routing = MoeFinalizeRouting(builder, moe_scale=args.routed_scaling_factor)
        # The vendor validates independent EP stages; fusion only runs for
        # the ordinary single-rank path.
        self.fuse_gateup_swiglu = (
            self.ep_size == 1 and
            os.environ.get("MK_GLM52_FUSED_GATEUP_SWIGLU", "1").strip().lower()
            not in {"0", "false", "off"})
        self.ep_comm = (
            MoeEPCommunication(builder, global_experts=self.global_experts,
                               ep_size=self.ep_size, ep_rank=self.ep_rank,
                               prefix=self.prefix)
            if self.ep_size > 1 else None)
        use_moe_ub = getattr(builder, "use_moe_ub", lambda op: True)
        self.fuse_gateup_ub = (self.fuse_gateup_swiglu
            and use_moe_ub("grouped_matmul_gateup_swiglu_ub")
            and os.getenv("MK_GLM52_FUSED_GATEUP_UB", "1") == "1")
        self.fuse_down_finalize = (self.ep_size == 1
            and use_moe_ub("grouped_matmul_finalize_ub")
            and os.getenv("MK_GLM52_FUSED_DOWN_FINALIZE", "1") == "1")

    def __call__(self, x: ShapeTensor, topk: ShapeTensor, expert_idx: ShapeTensor, *, skip1=None):
        """Build routing, grouped projections, activation, and combine."""
        expanded, row_idx, group_list, scale, active, depend = self.init_routing(x, expert_idx)
        routing_op = len(self.builder._graph._nodes) - 1
        row_idx = Abs(self.builder)(row_idx)
        record(f"{self.prefix}.counts", group_list)
        record(f"{self.prefix}.row_indices", row_idx)
        matrix = None
        if self.ep_comm is not None:
            global_cumsum = group_list
            expanded, scale, group_list, active, matrix = self.ep_comm(
                expanded, scale, global_cumsum)
            depend = group_list
            record(f"{self.prefix}.global_cumsum", global_cumsum)
            record(f"{self.prefix}.ep_cumsum_matrix", matrix)
        if self.fuse_gateup_ub:
            gate_up, quantized, quant_scale, origin, ready = (
                self.builder.make_grouped_matmul_gateup_swiglu_ub(
                    expanded, self.up_proj_local, group_list, scale,
                    self.up_scale_local, active, depend))
            up_op = len(self.builder._graph._nodes) - 1
        elif self.fuse_gateup_swiglu:
            gate_up, quantized, quant_scale, origin, ready = (
                self.builder.make_grouped_matmul_gateup_swiglu_quant(
                    expanded, self.up_proj_local, group_list, scale,
                    self.up_scale_local, active, depend))
            up_op = len(self.builder._graph._nodes) - 1
        else:
            gate_up, ready = self.builder.make_grouped_matmul_w4a8(
                expanded, self.up_proj_local, group_list, scale,
                self.up_scale_local, active_experts=active,
                expert_depend=depend)
            up_op = len(self.builder._graph._nodes) - 1
            quantized, quant_scale, origin, ready = self.activ(gate_up, group_list, ready)
        record(f"{self.prefix}.gate_up", gate_up)
        record(f"{self.prefix}.swiglu", origin)
        if self.fuse_down_finalize:
            down, output = self.builder.make_grouped_matmul_finalize_ub(
                quantized, self.down_proj_local, group_list, quant_scale,
                self.down_scale_local, active, ready, row_idx, expert_idx, topk,
                skip=skip1, routed_scale=self.args.routed_scaling_factor,
                dump_intermediates=getattr(current_context(), "dump", False))
            record(f"{self.prefix}.down", down)
            return record(f"{self.prefix}.output", output)
        down, _ = self.builder.make_grouped_matmul_w4a8(
            quantized, self.down_proj_local, group_list, quant_scale,
            self.down_scale_local, active_experts=active,
            expert_depend=ready)
        if self.ep_comm is not None:
            returned = self.ep_comm.combine(down, matrix)
            record(f"{self.prefix}.combine", returned)
            down = returned
        elif not self.fuse_gateup_ub:
            self.builder.register_inactive_expert_group(
                routing_op, up_op, len(self.builder._graph._nodes) - 1)
        record(f"{self.prefix}.down", down)
        output = self.finalize_routing(down, row_idx, expert_idx, topk, skip1=skip1)
        return record(f"{self.prefix}.output", output)


class Glm52MoE:
    """Router, routed experts, shared expert, and output reduction."""

    def __init__(self, builder: ReferenceModelBuilder, args, prefix: str = ""):
        self.builder, self.args, self.prefix = builder, args, prefix
        self.experts = Glm52MoEExpert(builder, args, prefix=f"{prefix}.experts")
        self.shared_experts = Glm52MoESharedExpert(builder, args, prefix=f"{prefix}.shared_experts")
        self.gate = MoeGating(builder, args.hidden_size, args.n_routed_experts,
                              args.num_experts_per_tok, prefix=f"{prefix}.gate",
                              scoring_func=args.scoring_func,
                              norm_topk_prob=args.norm_topk_prob)
        self.all_reduce = AllReduce(builder, args.tp_size)

    def __call__(self, x: ShapeTensor, *, info=None, layer_id=None):
        """Build routed and shared branches and combine them."""
        get = lambda name: layer_override(info, name, layer_id)
        topk, expert_idx, _ = self.gate(x, router_logits_override=get("moe_router_logits_overrides"))
        topk = use_override("moe_topk_weights", topk, get("moe_topk_weights_overrides"))
        expert_idx = use_override("moe_topk_ids", expert_idx, get("moe_topk_ids_overrides"))
        shared = self.shared_experts(x,
            gate_up_override=get("moe_shared_gate_up_output_overrides"),
            swiglu_override=get("moe_shared_swiglu_output_overrides"))
        shared = use_override("moe_shared_output", shared, get("moe_shared_output_overrides"))
        routed = get("moe_routed_output_overrides")
        combined = self.experts(x, topk, expert_idx, skip1=shared if routed is None else None)
        if routed is not None:
            routed = use_override("moe_routed_output", combined, routed)
            combined = tensor(routed.shape, routed.dtype)
            self.builder.make_add(routed, shared, combined)
        return record(f"{self.prefix}.output", self.all_reduce(combined))
