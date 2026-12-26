# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""TD MoE routing, sorting, and finalize op builders."""
from __future__ import annotations

from typing import Optional, Sequence, TYPE_CHECKING

import torch

from .. import _checks

if TYPE_CHECKING:
    from ...tiling.selector import TilingOptions
    from ...tiling.types import TilingRequest


class TDMoEBuilderMixin:
    """TD MoE routing, sorting, and finalize op builders."""

    def make_compact_active_experts(
        self,
        counts: torch.Tensor,
        active_experts: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        BLOCK_N: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register stable compaction as [count, ascending active expert IDs].

        Counts must be contiguous INT32/INT64 with shape (num_experts,).
        The separate INT32 output has shape (num_experts + 1,); its unused
        suffix is preserved. One tile runs even for an empty input.
        Both tensors must be on the same NPU device.
        BLOCK_N asserts the tiling spec's fixed compiled scan width (128).
        """
        del layer_id
        if counts.ndim != 1 or active_experts.shape != (counts.numel() + 1,):
            raise ValueError("expected counts[N] and active_experts[N + 1]")
        if counts.dtype not in (torch.int32, torch.int64) or active_experts.dtype != torch.int32:
            raise ValueError("counts must be INT32/INT64 and active_experts must be INT32")
        if not counts.is_contiguous() or not active_experts.is_contiguous():
            raise ValueError("counts and active_experts must be contiguous")
        if counts.device.type != "npu" or counts.device != active_experts.device:
            raise ValueError("counts and active_experts must be on the same NPU device")
        _checks._assert_no_io_overlap("compact_active_experts", [counts], [active_experts])
        return self._register_op(
            "compact_active_experts",
            [[counts], [active_experts]],
            tiling=tiling,
            tiling_fields={"BLOCK_N": BLOCK_N},
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_moe_gating_topk(
        self,
        input: torch.Tensor,
        y: torch.Tensor,
        expert_idx: torch.Tensor,
        *,
        k: int,
        bias: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
        prepared: Optional[Sequence[torch.Tensor]] = None,
        group_count: int = 1,
        k_group: int = 1,
        group_select_mode: int = 0,
        norm_type: int = 0,
        renorm: int = 0,
        routed_scaling_factor: float = 2.5,
        eps: float = 1e-20,
        out_mode: str = "all",
        out_flag: Optional[bool] = None,
        hash_flag: bool = False,
        round_bf16_io: bool = False,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register full-output GLM routing: 256 FP32 logits, FP32 bias, Top-8,
        one sigmoid group, BF16-rounded logits/weights, and unit output scale.
        The native tiler assigns contiguous rows to each task.
        """
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.moe_gating_topk import validate_gating

        if not isinstance(round_bf16_io, bool):
            raise TypeError("round_bf16_io must be bool")
        attrs = validate_gating(
            input,
            bias,
            y,
            expert_idx,
            out,
            k=k,
            group_count=group_count,
            k_group=k_group,
            group_select_mode=group_select_mode,
            norm_type=norm_type,
            renorm=renorm,
            routed_scaling_factor=routed_scaling_factor,
            eps=eps,
            out_mode=out_mode,
            out_flag=out_flag,
            hash_flag=hash_flag,
        )
        groups = attrs["group_count"]
        stride = (input.shape[1] // groups + 127) // 128 * 128
        expected_prepared = 1 + (bias is not None)
        if prepared is None:
            prepared = [
                self._allocate_tensor(
                    (input.shape[0], groups, stride),
                    torch.float32, input.device, name="moe_gating_topk.logits",
                )
            ]
            if bias is not None:
                prepared.append(
                    self._allocate_tensor(
                        (input.shape[0], groups, stride), torch.float32,
                        input.device, name="moe_gating_topk.bias")
                )
        else:
            prepared = list(prepared)
            if len(prepared) != expected_prepared:
                raise ValueError(
                    f"moe_gating_topk requires {expected_prepared} prepared workspace tensors"
                )
            expected_shape = (input.shape[0], groups, stride)
            if any(t.shape != expected_shape or t.dtype != torch.float32 for t in prepared):
                raise ValueError(
                    "moe_gating_topk prepared workspace must be FP32 with "
                    f"shape {expected_shape}"
                )
        _checks._assert_same_npu(
            "moe_gating_topk",
            [tensor for tensor in (input, bias, y, expert_idx, out, *prepared) if tensor is not None],
        )
        attrs = dict(layer_id=layer_id, group_stride=stride, round_bf16_io=round_bf16_io, **attrs)
        inputs = [input] + ([] if bias is None else [bias])
        outputs = [y, expert_idx] + ([out] if attrs["out_mode"] else [])
        return self._register_op(
            "moe_gating_topk", [inputs, [*outputs, *prepared]],
            extra_params=attrs, tiling=tiling, tiling_options=tiling_options, configs=configs,
        )

    def make_moe_init_routing(
        self,
        input: torch.Tensor,
        row_idx: torch.Tensor,
        expert_idx: torch.Tensor,
        expanded_x: torch.Tensor,
        expanded_row_idx: torch.Tensor,
        expanded_expert_idx: torch.Tensor,
        *,
        num_experts: int,
        layer_id: int = 0,
        tiling=None,
        tiling_options: Optional[TilingOptions] = None,
        configs=None,
    ) -> int:
        """Stable expert ordering; full expansion, no dropped routes.

        row_idx must permute [0,T*K); expert_idx values must be in [0,E).
        Ties preserve flattened expert_idx order. For source identifier s,
        expanded_row_idx[s] is its sorted destination and the feature is x[s%T].
        Single-tile sorting implementation, limited to 2048 routes. Up to 256
        routes use repeated max reductions; larger inputs use al.sort. Integer
        keys are sorted as FP32 under an exact-representation bound; scratch
        and permutation decoding remain INT32. Small inputs use at least 256
        sort slots, with dummy routes excluded from the T*K public outputs.
        Validates index ranges and the row permutation on-device each replay,
        before public output writes. Blade's debug compilation reports invalid
        values with device assertions. Metadata is written in contiguous
        batches using sort-based permutation inversions; features copy by row.
        Private scratch holds six INT32 sort buffers. One node and one exported compute;
        Python auto tiling selects the feature block, with NUM_WORKERS fixed to 1.
        Returns one op_id. Final-stage tiling/config dictionaries are accepted,
        but BLOCK_R must cover the full sort width and NUM_WORKERS must be 1.
        Dictionaries referring to removed stages are rejected.
        """
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.moe_init_routing import validate_routing, routing_sort_width

        attrs = validate_routing(
            input,
            row_idx,
            expert_idx,
            expanded_x,
            expanded_row_idx,
            expanded_expert_idx,
            num_experts=num_experts,
        )
        _checks._assert_same_npu(
            "moe_init_routing",
            [input, row_idx, expert_idx, expanded_x, expanded_row_idx, expanded_expert_idx],
        )
        # Keep the final-stage mapping accepted by the previous interface,
        # and also allow a direct TilingRequest/config list for this single op.
        # Removed stage names are rejected rather than silently ignored.
        from collections.abc import Mapping

        if isinstance(tiling, Mapping):
            if set(tiling) - {"moe_init_routing"}:
                raise ValueError("single-compute routing only accepts moe_init_routing tiling")
            tiling = tiling.get("moe_init_routing")
        if isinstance(configs, Mapping):
            if set(configs) - {"moe_init_routing"}:
                raise ValueError("single-compute routing only accepts moe_init_routing configs")
            configs = configs.get("moe_init_routing")
        width = routing_sort_width(row_idx.numel())
        ordered = self._allocate_tensor(
            (6, width), torch.int32, input.device, name="moe_init_routing.ordered")
        return self._register_op(
            "moe_init_routing",
            [[input, row_idx, expert_idx], [expanded_x, expanded_row_idx, expanded_expert_idx, ordered]],
            extra_params=dict(layer_id=layer_id, **attrs),
            tiling=tiling, tiling_options=tiling_options, configs=configs,
        )

    def make_moe_init_routing_v3(
        self,
        x: torch.Tensor,
        expert_idx: torch.Tensor,
        expanded_row_idx: torch.Tensor,
        sort_expert_and_token_count: torch.Tensor,
        expanded_x: torch.Tensor,
        expanded_scale: torch.Tensor,
        layer_id: int = 0,
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Gather pre-sorted BF16 routes into FP8 E4M3FN with E8M0 scales.

        Ports follow make_ascendc_moe_init_routing_v3. Sort/count owns the
        permutation and fixed 256-expert metadata. This op performs no sort;
        The TD kernel requires K=8, H divisible by 1024 and 32-byte-aligned ports. Output capacity is
        T*K rows; expertTotalCount in the workspace selects the written prefix.
        Rows beyond that prefix are left untouched.
        """
        from triton_dist.mega_kernel_ascend.models_blade.tiling.ops.moe_init_routing_v3 import validate_quantized_routing

        inputs = [x, expert_idx, expanded_row_idx, sort_expert_and_token_count]
        outputs = [expanded_x, expanded_scale]
        validate_quantized_routing(*inputs, *outputs)
        _checks._assert_same_npu("moe_init_routing_v3", inputs + outputs)
        op_id = self._register_op(
            "moe_init_routing_v3", [inputs, outputs],
            extra_params=dict(layer_id=layer_id),
            tiling=tiling, tiling_options=tiling_options, configs=configs,
        )
        return op_id

    def make_moe_sort_expertidx_and_token_count(
        self,
        expert_idx: torch.Tensor,
        sort_expert_and_token_count: torch.Tensor,
        source_row_to_dst: torch.Tensor,
        expert_tokens_count: torch.Tensor,
        active_experts: torch.Tensor,
        *,
        tiling: Optional[TilingRequest] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
    ) -> int:
        """Register MoE routing sort + token-count metadata (one tile).

        ``expert_idx`` is int32[tokens, top_k] (token-major; the runtime
        args are N = tokens*top_k, TOP_K = top_k and the v1 full-space
        expert shard expertStart=0 / expertEnd=256 -- the AscendC ``n``
        / ``k`` / ``expertStart`` / ``expertEnd`` tiling fields -- plus
        the reserved single-core VBS work split). The
        five-slot ABI mirrors AscendC
        moe_init_routing_v2: ``sort_expert_and_token_count``
        (int32[>= Align8(N)*2 + actualExpertNum + 1]) is both
        the sorted-ids output (segment [0, N)) and the workspace --
        token-major dst->src row map at [Align8(N), 2*Align8(N)),
        expert_total_count = N at Align8(N)*2 + 256, also mirrored at
        Align8(N)*2 + Align(activeCount,4). Align8 rounds int32 counts
        to a 32-byte block. ``source_row_to_dst`` (int32[N]) is the
        K-major map: the sorted slot of element (token, k) at k*tokens +
        token (AscendC sourceRowGm). The expert space is the fixed
        tiling constant expertStart=0 / expertEnd=256 (actualExpertNum =
        expertNum = 256): ``expert_tokens_count``/``active_experts``
        shapes must match the 256-wide space, never define it.
        Downstream consumers of the sorted ids can pass
        ``sort_expert_and_token_count[:N]`` (a contiguous prefix view).
        """
        n = expert_idx.numel()
        e = expert_tokens_count.numel()
        assert expert_idx.ndim == 2, (
            "moe_sort_expertidx_and_token_count requires expert_idx as "
            "int32[tokens, top_k]")
        assert expert_idx.dtype == torch.int32
        assert sort_expert_and_token_count.dtype == torch.int32
        assert source_row_to_dst.dtype == torch.int32
        assert expert_tokens_count.dtype == torch.int64
        assert active_experts.dtype == torch.int32
        assert source_row_to_dst.numel() == n
        # The expert space is the fixed tiling constant expertStart=0 /
        # expertEnd=256 (the AscendC tiling fields), not a shape choice.
        assert e == 256, (
            "moe_sort_expertidx_and_token_count fixes the expert space at "
            f"256 (expertEnd - expertStart), got {e}")
        assert active_experts.numel() == e + 1
        ws_min = ((n + 7) // 8 * 8) * 2 + e + 1
        assert sort_expert_and_token_count.numel() >= ws_min, (
            f"moe_sort_expertidx_and_token_count needs >= {ws_min} int32 "
            f"elements (Align8(N)*2 + actualExpertNum + 1), got "
            f"{sort_expert_and_token_count.numel()}")
        # The sort is a whole-array op: contiguous layout on one NPU.
        assert expert_idx.is_contiguous() \
            and sort_expert_and_token_count.is_contiguous() \
            and source_row_to_dst.is_contiguous() \
            and expert_tokens_count.is_contiguous() \
            and active_experts.is_contiguous(), (
            "moe_sort_expertidx_and_token_count requires contiguous tensors")
        _checks._assert_same_npu(
            "moe_sort_expertidx_and_token_count",
            (expert_idx, sort_expert_and_token_count, source_row_to_dst,
             expert_tokens_count, active_experts))
        return self._register_op(
            "moe_sort_expertidx_and_token_count",
            [[expert_idx],
             [sort_expert_and_token_count, source_row_to_dst,
              expert_tokens_count, active_experts]],
            tiling=tiling,
            tiling_options=tiling_options,
            configs=configs,
        )

    def make_moe_finalize_routing_v2(
        self,
        expanded_x: torch.Tensor,
        expanded_src_to_dst_row: torch.Tensor,
        out: torch.Tensor,
        *,
        skip1: Optional[torch.Tensor] = None,
        skip2: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        scales: Optional[torch.Tensor] = None,
        expert_for_source_row: Optional[torch.Tensor] = None,
        drop_pad_mode: int = 0,
        round_routed_before_skip: bool = False,
        moe_scale: float = 2.5,
        tiling: Optional[TilingRequest] = None,
        TILE_ROWS: Optional[int] = None,
        BLOCK_M: Optional[int] = None,
        BLOCK_H: Optional[int] = None,
        tiling_options: Optional[TilingOptions] = None,
        configs: Optional[Sequence] = None,
        skip1_placeholder: Optional[torch.Tensor] = None,
        skip2_placeholder: Optional[torch.Tensor] = None,
        bias_placeholder: Optional[torch.Tensor] = None,
        scales_placeholder: Optional[torch.Tensor] = None,
        expert_placeholder: Optional[torch.Tensor] = None,
    ) -> int:
        """Register MoE finalize routing matching Ascend `moe_finalize_routing_v2`.

        Inputs (must match Ascend op port order):
          [0] `expanded_x`            — FN expanded outputs `[expandedLen, H]`
          [1] `expanded_src_to_dst_row` — int32 source-row map `[expandedLen]`;
              `drop_pad_mode=0` reads it column-major `[K, tokens]`
              (entry `k * tokens + n`), `drop_pad_mode=2` row-major
              `[tokens, K]` (the flattened routing Permutation output).
        Optional inputs (`None` keeps the slot and marks it null):
          [2] `skip1`, [3] `skip2`    — `[numTokens, H]` residuals
          [4] `bias`                  — `[numExperts, H]`, needs [6]
          [5] `scales`                — `[numTokens, K]` routing weights
          [6] `expert_for_source_row` — int32 `[numTokens, K]` (with bias)
        Output:
          [0] `out` — `[numTokens, H]`, same dtype as `expanded_x`.

        Supported dtypes are BF16/FP32 activations (skips and bias must
        match, `out` included) with BF16/FP32 `scales`; the row maps are
        int32.  A `src_to_dst` entry of -1 marks a dropped (token, expert)
        slot whose whole routed term is skipped (the AscendC drop_pad_mode
        1/3 kernels add `scale * bias` there and are not supported).
        GLM decode uses BF16 activations with FP32 `scales` and optionally
        `round_routed_before_skip` (no-bias only, as in the AscendC
        registration); the routed accumulation is rounded to the output
        dtype, scaled by `moe_scale`, rounded again and only then added to
        the skips, exactly as the Ascend kernel does.
        """
        assert expanded_x.ndim == 2 and expanded_src_to_dst_row.ndim == 1
        assert out.ndim == 2
        assert expanded_x.dtype in (torch.bfloat16, torch.float32), (
            "moe_finalize_routing_v2 supports BF16/FP32 activations, got "
            f"{expanded_x.dtype}")
        assert out.dtype == expanded_x.dtype
        assert expanded_src_to_dst_row.dtype == torch.int32
        assert drop_pad_mode in (0, 2), (
            f"drop_pad_mode must be 0 or 2, got {drop_pad_mode}")
        num_tokens, hidden = out.shape
        assert expanded_x.shape[1] == hidden
        assert expanded_src_to_dst_row.numel() == expanded_x.shape[0]
        if skip1 is not None:
            assert skip1.shape == (num_tokens, hidden)
            assert skip1.dtype == expanded_x.dtype
        if skip2 is not None:
            assert skip2.shape == (num_tokens, hidden)
            assert skip2.dtype == expanded_x.dtype
        if bias is not None:
            assert bias.ndim == 2 and bias.shape[1] == hidden
            assert bias.dtype == expanded_x.dtype
        if scales is not None:
            assert scales.ndim == 2 and scales.shape[0] == num_tokens
            assert scales.dtype in (torch.bfloat16, torch.float32)
        if expert_for_source_row is not None:
            assert expert_for_source_row.ndim == 2
            assert expert_for_source_row.shape[0] == num_tokens
            assert expert_for_source_row.dtype == torch.int32
            assert bias is not None, "expert_for_source_row needs bias"
            if scales is not None:
                assert scales.shape[1] == expert_for_source_row.shape[1], (
                    "scales and expert_for_source_row must agree on K")
        if bias is not None:
            assert expert_for_source_row is not None, "bias needs expert_for_source_row"
            assert bias.shape[0] > 0
            assert bias.shape[0] >= expert_for_source_row.shape[1]
        if round_routed_before_skip:
            assert bias is None, (
                "round_routed_before_skip follows the AscendC no-bias CutH "
                "path; bias must be None")
            if scales is not None:
                num_k = scales.shape[1]
            elif expert_for_source_row is not None:
                num_k = expert_for_source_row.shape[1]
            else:
                raise AssertionError(
                    "round_routed_before_skip needs scales or "
                    "expert_for_source_row to derive K")
            assert num_k * num_tokens == expanded_x.shape[0]

        # The kernel derives every address from the row stride (``row * H + h``
        # and ``k * M`` / ``rows * K``), so an operand that is a non-contiguous
        # view (transpose, slice, expand) would silently read or write the
        # wrong elements.  Optional slots left as None are never dereferenced
        # (the kernel skips them through the ``*_NULL`` flags), so only the
        # tensors actually handed to the kernel are checked.
        operands = {
            "expanded_x": expanded_x,
            "expanded_src_to_dst_row": expanded_src_to_dst_row,
            "out": out,
        }
        for name, tensor in (
            ("skip1", skip1),
            ("skip2", skip2),
            ("bias", bias),
            ("scales", scales),
            ("expert_for_source_row", expert_for_source_row),
        ):
            if tensor is not None:
                operands[name] = tensor
        noncontiguous = [
            name for name, tensor in operands.items() if not tensor.is_contiguous()
        ]
        assert not noncontiguous, (
            "moe_finalize_routing_v2 addresses every operand assuming a "
            "contiguous layout; call .contiguous() first for: "
            f"{', '.join(noncontiguous)}")
        anchor = operands["expanded_x"]
        for name, tensor in operands.items():
            assert tensor.device == anchor.device, (
                f"moe_finalize_routing_v2 operands must all live on the same "
                f"device, got {name} on {tensor.device} and expanded_x on "
                f"{anchor.device}")

        device = expanded_x.device
        dtype = expanded_x.dtype
        skip1_t = (
            skip1 if skip1 is not None else
            skip1_placeholder if skip1_placeholder is not None else
            self._allocate_tensor((1, hidden), dtype, device,
                                  name="moe_finalize.skip1")
        )
        skip2_t = (
            skip2 if skip2 is not None else
            skip2_placeholder if skip2_placeholder is not None else
            self._allocate_tensor((1, hidden), dtype, device,
                                  name="moe_finalize.skip2")
        )
        bias_t = (
            bias if bias is not None else
            bias_placeholder if bias_placeholder is not None else
            self._allocate_tensor((1, hidden), dtype, device,
                                  name="moe_finalize.bias")
        )
        scales_t = (
            scales
            if scales is not None
            else scales_placeholder
            if scales_placeholder is not None
            else self._allocate_tensor((num_tokens, 1), torch.float32, device,
                                       name="moe_finalize.scales")
        )
        expert_t = (
            expert_for_source_row
            if expert_for_source_row is not None
            else expert_placeholder
            if expert_placeholder is not None
            else self._allocate_tensor((num_tokens, 1), torch.int32, device,
                                       name="moe_finalize.expert")
        )
        return self._register_op(
            "moe_finalize_routing_v2",
            [[expanded_x, expanded_src_to_dst_row, skip1_t, skip2_t,
              bias_t, scales_t, expert_t], [out]],
            tiling=tiling,
            tiling_fields={
                "TILE_ROWS": TILE_ROWS,
                "BLOCK_M": BLOCK_M,
                "BLOCK_H": BLOCK_H,
            },
            tiling_options=tiling_options,
            configs=configs,
            extra_params={
                "skip1_null": int(skip1 is None),
                "skip2_null": int(skip2 is None),
                "bias_null": int(bias is None),
                "scales_null": int(scales is None),
                "drop_pad_mode": int(drop_pad_mode),
                "round_routed_before_skip": int(round_routed_before_skip),
                "moe_scale": float(moe_scale),
            },
        )


__all__ = ["TDMoEBuilderMixin"]
