# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Shape metadata and the model-side builder adapter for GLM5.2.

Model code calls fixed reference contracts backed by AscendC operators.
"""
from __future__ import annotations

import os
from typing import Any, Sequence, Tuple

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.tiling import TilingOptions

from .tiling import (
    GROUPED_W4A8_OPS,
    Glm52GroupedMatmulGateupSwigluW4a8NTilesSpec,
    Glm52GroupedMatmulGateupSwigluW4a8Spec,
    Glm52GroupedMatmulW4a8NTilesSpec,
    Glm52GroupedMatmulW4a8Spec,
    grouped_w4a8_tiling_inputs,
)

_NEXT_PTR = 0x100000


def _reserve_storage(nbytes: int) -> int:
    """Reserve disjoint synthetic address ranges, including large weights."""
    global _NEXT_PTR
    pointer = _NEXT_PTR
    _NEXT_PTR += max(0x10000, ((nbytes + 0xFFFF) // 0x10000) * 0x10000)
    return pointer


def _product(values: Sequence[int]) -> int:
    """Return the product of shape extents for metadata view validation."""
    result = 1
    for value in values:
        result *= int(value)
    return result


def _dtype_size(dtype: torch.dtype) -> int:
    """Return the byte width used by shape-only resource accounting."""
    if dtype in (torch.float8_e4m3fn, torch.float8_e5m2,
                 getattr(torch, "float8_e8m0fnu", object()), torch.uint8,
                 torch.int8, torch.bool):
        return 1
    if dtype in (torch.float16, torch.bfloat16, torch.int16, torch.uint16):
        return 2
    if dtype in (torch.float32, torch.int32):
        return 4
    if dtype in (torch.float64, torch.int64):
        return 8
    return 2


class ShapeTensor:
    """Small tensor metadata object accepted by graph registration and tiling."""

    def __init__(self, shape: Sequence[int], dtype: torch.dtype = torch.bfloat16,
                 *, name: str = "", value: Any = None, no_reuse: bool = False):
        self.shape = tuple(int(x) for x in shape)
        self.dtype = dtype
        self.layout = "contiguous"
        self.name = name
        self._value = value
        self._ptr = _reserve_storage(self.nbytes)
        self._allocation = self
        self._device = torch.device("cpu")
        # Some control/data paths must keep a distinct physical allocation
        # even when the tile DAG proves a local lifetime gap.  The marker is
        # stored on the allocation root so all metadata views share it.
        self._no_reuse = bool(no_reuse)
        # Shape-only tensors carry metadata and synthetic addresses.  They
        # must never be mistaken for executable host tensors, but AscendC
        # host tiling is allowed to inspect their shape/dtype without a real
        # NPU allocation.
        self._shape_only = True

    def mark_no_reuse(self) -> "ShapeTensor":
        """Pin this logical allocation during graph storage planning."""
        self._allocation._no_reuse = True
        return self

    @property
    def ndim(self) -> int:
        """Return the logical rank."""
        return len(self.shape)

    def numel(self) -> int:
        """Return the logical element count without allocating storage."""
        result = 1
        for extent in self.shape:
            result *= max(int(extent), 0)
        return result

    def element_size(self) -> int:
        """Return scalar width for footprint and resource estimates."""
        return _dtype_size(self.dtype)

    @property
    def nbytes(self) -> int:
        """Return the logical storage size."""
        return self.numel() * self.element_size()

    def data_ptr(self) -> int:
        """Return a stable synthetic pointer for graph identity."""
        return self._ptr

    def stride(self) -> Tuple[int, ...]:
        """Return contiguous strides or the strides of a transposed view."""
        if hasattr(self, "_strides"):
            return self._strides
        values, running = [], 1
        for extent in reversed(self.shape):
            values.append(running)
            running *= max(int(extent), 1)
        return tuple(reversed(values))

    def swapaxes(self, axis0: int, axis1: int) -> "ShapeTensor":
        """Describe a transposed output view without allocating a token buffer."""
        if not -self.ndim <= axis0 < self.ndim or not -self.ndim <= axis1 < self.ndim:
            raise IndexError("swapaxes axis out of range")
        axis0, axis1 = axis0 % self.ndim, axis1 % self.ndim
        shape, strides = list(self.shape), list(self.stride())
        shape[axis0], shape[axis1] = shape[axis1], shape[axis0]
        strides[axis0], strides[axis1] = strides[axis1], strides[axis0]
        view = ShapeTensor(shape, self.dtype, name=self.name)
        view._ptr, view._allocation, view._device = self._ptr, self._allocation, self._device
        view._strides = tuple(strides)
        return view

    def reshape(self, *shape) -> "ShapeTensor":
        """Return a metadata view with the same synthetic storage identity."""
        if hasattr(self, "_strides"):
            raise ValueError("reshape of a transposed ShapeTensor requires materialization")
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        shape = tuple(int(value) for value in shape)
        if any(value < -1 for value in shape):
            raise ValueError("reshape dimensions must be non-negative or -1")
        unknown = [index for index, value in enumerate(shape) if value == -1]
        if len(unknown) > 1:
            raise ValueError("ShapeTensor.reshape accepts at most one -1")
        known = 1
        for value in shape:
            if value != -1:
                known *= value
        if unknown:
            if known == 0 or self.numel() % known:
                raise ValueError("reshape dimensions do not match numel")
            shape = shape[:unknown[0]] + (self.numel() // known,) + shape[unknown[0] + 1:]
        if self.numel() != _product(shape):
            raise ValueError("reshape dimensions do not match numel")
        view = ShapeTensor(shape, self.dtype, name=self.name, value=self._value)
        view._ptr = self._ptr
        view._allocation = self._allocation
        view._device = self._device
        return view

    def __getitem__(self, key):
        """Return a leading-dimension metadata view (EP expert shard)."""
        if not isinstance(key, slice) or key.step not in (None, 1):
            raise TypeError("ShapeTensor only supports a leading-dim slice")
        if self.ndim == 0:
            raise IndexError("cannot slice a scalar ShapeTensor")
        start, stop, _ = key.indices(self.shape[0])
        if stop < start:
            raise IndexError("slice stop precedes start")
        if (start, stop) == (0, self.shape[0]):
            return self
        shape = (stop - start,) + self.shape[1:]
        view = ShapeTensor(shape, self.dtype, name=self.name, value=self._value)
        view._ptr = self._ptr + start * self.stride()[0] * self.element_size()
        view._allocation = self._allocation
        view._device = self._device
        if hasattr(self, "_strides"):
            view._strides = self._strides
        return view

    def is_contiguous(self) -> bool:
        """Check layout metadata, including transposed output views."""
        expected = 1
        for extent, stride in zip(reversed(self.shape), reversed(self.stride())):
            if extent == 0:
                return True
            if extent != 1 and stride != expected:
                return False
            expected *= extent
        return True

    def detach(self) -> "ShapeTensor":
        """Return an alias; shape metadata carries no autograd state."""
        return self.reshape(self.shape)

    def as_strided(self, size, stride, storage_offset=None) -> "ShapeTensor":
        """Support the same-layout aliases used by in-place AscendC entries."""
        if (tuple(size) != self.shape or tuple(stride) != self.stride()
                or storage_offset not in (None, 0)):
            raise ValueError("ShapeTensor.as_strided only supports same-layout aliases")
        return self.reshape(self.shape)

    def view(self, dtype):
        """Reinterpret equal-width metadata storage for signed/unsigned ABI aliases."""
        if _dtype_size(dtype) != self.element_size():
            raise ValueError("metadata dtype views require equal scalar widths")
        view = ShapeTensor(self.shape, dtype, name=self.name, value=self._value)
        view._ptr = self._ptr
        view._allocation = self._allocation
        view._device = self._device
        return view

    def reinterpret(self, dtype):
        """A raw workspace byte view; no device conversion is performed."""
        size = _dtype_size(dtype)
        if self.nbytes % size:
            raise ValueError("unaligned byte reinterpretation")
        view = ShapeTensor((self.nbytes // size,), dtype, name=self.name)
        view._ptr, view._allocation, view._device = self._ptr, self._allocation, self._device
        return view

    def item(self):
        """Return the scalar payload used by shape-only metadata tensors."""
        if self.numel() == 1 and self._value is not None:
            return self._value
        raise ValueError("ShapeTensor.item() requires an explicit scalar value")

    @property
    def device(self):
        """Expose a CPU device so graph construction remains host-only."""
        return self._device


def tensor(shape: Sequence[int], dtype: torch.dtype = torch.bfloat16,
           *, name: str = "", value: Any = None,
           no_reuse: bool = False) -> ShapeTensor:
    """Allocate through the active model context, otherwise construct metadata."""
    from .context import current_context
    context = current_context()
    if context is not None:
        return context.tensor(shape, dtype, name=name, value=value,
                             no_reuse=no_reuse)
    return ShapeTensor(shape, dtype=dtype, name=name, value=value,
                       no_reuse=no_reuse)


def rows(value: ShapeTensor) -> int:
    """Flatten all dimensions except the final feature dimension."""
    return max(value.numel() // max(int(value.shape[-1]), 1), 1)


def workspace(name, size):
    """Use the native default or an explicit runtime byte-size override."""
    from .context import RuntimeContext, current_context
    ctx = current_context()
    if isinstance(ctx, RuntimeContext):
        return ctx.workspace(name, size)
    return tensor((size,), torch.uint8, name=name)


# Golden declares 64M BF16 elements for finalize routing.  The TD workspace
# is an untyped byte allocation, so the equivalent capacity is 128 MiB.
MOE_FINALIZE_WORKSPACE_BYTES = 64 * 1024 * 1024 * 2


DEFAULT_MOE_EXPERT_LANES = 32
DEFAULT_MOE_DOWN_BLOCK_N = 256
VALID_MOE_DOWN_WORK_DOMAINS = frozenset({"whole_expert", "expert_n_tiles"})
DEFAULT_MOE_GATEUP_BLOCK_N = 256
VALID_MOE_GATEUP_WORK_DOMAINS = VALID_MOE_DOWN_WORK_DOMAINS


def validate_moe_expert_lanes(value: Any, *, name: str = "moe_expert_lanes") -> int:
    """Validate a positive integer MoE expert lane limit."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value}")
    return int(value)


def validate_moe_down_work_domain(value: Any, *, name: str = "moe_down_work_domain") -> str:
    """Validate an explicit MoE Down execution work domain."""
    if not isinstance(value, str) or value not in VALID_MOE_DOWN_WORK_DOMAINS:
        raise ValueError(
            f"{name} must be one of {sorted(VALID_MOE_DOWN_WORK_DOMAINS)}, got {value!r}"
        )
    return value


def validate_moe_down_block_n(value: Any, *, name: str = "moe_down_block_n") -> int:
    """Validate output N-block width aligned to native 16-column fractals."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value <= 0 or (value % 16) != 0:
        raise ValueError(f"{name} must be a positive multiple of 16, got {value}")
    return int(value)


def validate_moe_gateup_work_domain(value: Any, *, name: str = "moe_gateup_work_domain") -> str:
    """Validate an explicit MoE GateUp+SwiGLU execution work domain."""
    if not isinstance(value, str) or value not in VALID_MOE_GATEUP_WORK_DOMAINS:
        raise ValueError(
            f"{name} must be one of {sorted(VALID_MOE_GATEUP_WORK_DOMAINS)}, got {value!r}"
        )
    return value


def validate_moe_gateup_block_n(value: Any, *, name: str = "moe_gateup_block_n") -> int:
    """Validate paired GateUp N-block width (128 or a positive multiple of 256 <= 8192)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if not (value == 128 or (256 <= value <= 8192 and (value % 256) == 0)):
        raise ValueError(f"{name} must be 128 or a multiple of 256 in [256, 8192], got {value}")
    return int(value)


def moe_n_tiles_max_m() -> int:
    """Maximum expanded routed rows (M = T * topk) allowed for expert_n_tiles."""
    raw = os.environ.get("MK_MOE_N_TILES_MAX_M", "4096")
    val = int(raw)
    if val <= 0 or val > 4096:
        raise ValueError(f"MK_MOE_N_TILES_MAX_M must be in [1, 4096], got {val}")
    return val


def moe_n_tiles_partitions(dispatch_workers: int | None = None) -> int:
    """Return active-expert partition count dividing dispatch_workers cleanly."""
    raw = os.environ.get("MK_MOE_N_TILES_PARTITIONS", "1").strip()
    val = int(raw or "1")
    if val <= 0:
        raise ValueError(f"MK_MOE_N_TILES_PARTITIONS must be positive, got {val}")
    if dispatch_workers is not None and (val > dispatch_workers or (dispatch_workers % val) != 0):
        raise ValueError(
            f"MK_MOE_N_TILES_PARTITIONS={val} must divide dispatch_workers={dispatch_workers}"
        )
    return val


def moe_down_block_n_override() -> int | None:
    """Optional env override for MoE Down N-tile block width."""
    raw = os.environ.get("MK_MOE_DOWN_BLOCK_N", "").strip()
    return validate_moe_down_block_n(int(raw), name="MK_MOE_DOWN_BLOCK_N") if raw else None


def moe_gateup_block_n_override() -> int | None:
    """Optional env override for MoE GateUp paired N-tile block width."""
    raw = os.environ.get("MK_MOE_GATEUP_BLOCK_N", "").strip()
    return validate_moe_gateup_block_n(int(raw), name="MK_MOE_GATEUP_BLOCK_N") if raw else None


class ReferenceModelBuilder(ModelBuilder):
    """Reference operator contracts implemented through native AscendC entries."""

    _MOE_NO_REUSE_OP_TYPES = frozenset({
        "ascendc_grouped_matmul_w4a8_swiglu_ub",
        "ascendc_grouped_matmul_w4a8_finalize_ub", "grouped_matmul_finalize_ub_w4a8",
        "moe_gating_topk", "ascendc_moe_gating_topk",
        "moe_sort_expertidx_and_token_count",
        "ascendc_moe_sort_expertidx_and_token_count",
        "moe_init_routing", "ascendc_moe_init_routing",
        "moe_init_routing_v3", "ascendc_moe_init_routing_v3",
        "grouped_matmul_w4a8", "ascendc_grouped_matmul_down",
        "ascendc_grouped_matmul_down_n_tiles",
        "grouped_matmul_w4a8_swiglu_quant",
        "ascendc_grouped_matmul_gateup_swiglu",
        "ascendc_grouped_matmul_gateup_swiglu_n_tiles",
        "swiglu_group_quant", "ascendc_swiglu_group_quant",
        "moe_finalize_routing_v2", "ascendc_moe_finalize_routing_v2",
    })

    def __init__(self, *args, moe_expert_lanes=None,
                 moe_down_work_domain="whole_expert", moe_down_block_n=None,
                 moe_gateup_work_domain="whole_expert", moe_gateup_block_n=None,
                 **kwargs):
        # Hidden operator workspaces must follow the same ShapeTensor/context
        # policy as ordinary model outputs.  Callers can pass
        # ``tensor_allocator=None`` explicitly for a real standalone run.
        kwargs.setdefault("tensor_allocator", tensor)
        self._moe_expert_lanes = (
            None
            if moe_expert_lanes is None
            else validate_moe_expert_lanes(moe_expert_lanes, name="moe_expert_lanes")
        )
        self._moe_down_work_domain = validate_moe_down_work_domain(moe_down_work_domain)
        self._moe_down_block_n = (
            None
            if moe_down_block_n is None
            else validate_moe_down_block_n(moe_down_block_n)
        )
        self._moe_down_selected_domains = []
        self._moe_gateup_work_domain = validate_moe_gateup_work_domain(moe_gateup_work_domain)
        self._moe_gateup_block_n = (
            None
            if moe_gateup_block_n is None
            else validate_moe_gateup_block_n(moe_gateup_block_n)
        )
        self._moe_gateup_selected_domains = []
        super().__init__(*args, **kwargs)
        self.set_tiling_spec("ascendc_grouped_matmul_down", Glm52GroupedMatmulW4a8Spec())
        self.set_tiling_spec(
            "ascendc_grouped_matmul_down_n_tiles", Glm52GroupedMatmulW4a8NTilesSpec(),
        )
        self.set_tiling_spec(
            "ascendc_grouped_matmul_gateup_swiglu", Glm52GroupedMatmulGateupSwigluW4a8Spec(),
        )
        from .tiling import Glm52GroupedMatmulUbSpec
        from ...tiling.ops.ascendc.ascendc_grouped_matmul_ub import GATEUP, FINALIZE
        for op, spec in (("ascendc_grouped_matmul_w4a8_swiglu_ub", GATEUP),
                         ("ascendc_grouped_matmul_w4a8_finalize_ub", FINALIZE)):
            self.set_tiling_spec(op, Glm52GroupedMatmulUbSpec(spec.key, spec.wire_name))
        self.set_tiling_spec(
            "ascendc_grouped_matmul_gateup_swiglu_n_tiles",
            Glm52GroupedMatmulGateupSwigluW4a8NTilesSpec(),
        )

    def _resolve_moe_dispatch_workers(self) -> int:
        """Return legal dispatch worker count derived from hardware launch width."""
        return self._default_moe_expert_lanes()

    def _default_moe_expert_lanes(self) -> int:
        hw = getattr(self, "_hardware", None)
        aic_count = getattr(hw, "aic_count", None) if hw is not None else None
        if aic_count is not None and int(aic_count) > 0:
            intended = getattr(self, "_intended_block_dim", None)
            if intended is not None and int(intended) > 0:
                return min(int(intended), int(aic_count))
            return int(aic_count)
        return DEFAULT_MOE_EXPERT_LANES

    def _resolve_moe_expert_lanes(self, num_experts: int, explicit: int | None = None) -> int:
        n_exp = int(num_experts)
        if n_exp <= 0:
            raise ValueError(f"num_experts must be positive, got {n_exp}")
        if explicit is not None:
            return validate_moe_expert_lanes(explicit, name="expert_tile_count")
        limit = self._default_moe_expert_lanes() if self._moe_expert_lanes is None else self._moe_expert_lanes
        return min(n_exp, limit)

    def _ascendc_tiling(self, op, inputs, outputs, attrs=None, *, input_shape_overrides=None):
        if op in GROUPED_W4A8_OPS:
            inputs = grouped_w4a8_tiling_inputs(inputs)
        return super()._ascendc_tiling(op, inputs, outputs, attrs=attrs,
                                      input_shape_overrides=input_shape_overrides)

    def _register_op(self, op_type, io_tensors, **kwargs):
        if op_type.startswith("ascendc_") and kwargs.get("tiling_options") is None:
            kwargs["tiling_options"] = TilingOptions()
        self._mark_moe_shape_tensors_no_reuse(op_type, io_tensors)
        return super()._register_op(op_type, io_tensors, **kwargs)

    @classmethod
    def _mark_moe_shape_tensors_no_reuse(cls, op_type, io_tensors):
        """Pin GLM MoE graph allocations without changing generic builder rules."""
        if op_type not in cls._MOE_NO_REUSE_OP_TYPES:
            return
        for group in io_tensors:
            for value in group:
                if getattr(value, "_shape_only", False):
                    value.mark_no_reuse()

    def make_gather_v2(self, weight, indices, output=None, **kwargs):
        if output is None:
            output = tensor((indices.numel(), weight.shape[-1]), weight.dtype)
        super().make_ascendc_gather_v2(weight, indices, output, **kwargs)
        return output

    def make_dynamic_mx_quant(self, x, y=None, scale=None, **kwargs):
        if y is None:
            y = tensor(x.shape, torch.float8_e4m3fn)
        if scale is None:
            scale = tensor((x.shape[0], (x.shape[1] + 63) // 64, 2), torch.uint8)
        super().make_ascendc_dynamic_mx_quant(x, y, scale, **kwargs)
        return y, scale

    def make_dynamic_quant_v2(self, x, **kwargs):
        shape = x.shape
        source = x.reshape(-1, shape[-1])
        y = tensor(source.shape, torch.float8_e4m3fn)
        scale = tensor((source.shape[0],), torch.float32)
        offset = tensor(scale.shape, torch.float32)
        super().make_ascendc_dynamic_quant_v2(source, y, scale, offset,
                                            **kwargs)
        return y.reshape(shape), scale.reshape(shape[:-1])

    def make_rms_norm_dynamic_mxfp8(self, x, weight, eps, **kwargs):
        if x.dtype != torch.float32:
            raise ValueError("reference RMSNormMX input must be FP32")
        y = tensor(x.shape, torch.float8_e4m3fn)
        scale = tensor((x.shape[0], (x.shape[1] + 31) // 32), torch.uint8)
        super().make_ascendc_rms_norm_dynamic_mxfp8(x, weight, y, scale,
                                                 rms_eps=eps, **kwargs)
        return y, scale

    def make_rms_norm_rope_scatter(self, x, weight, sin, cos, cache, slots, eps):
        if x.dtype != torch.float32 or slots.dtype != torch.int64:
            raise ValueError("reference KV scatter requires FP32 input / INT64 slots")
        if cache.ndim != 4:
            raise ValueError("reference KV cache must be packed PA_BSND records")
        super().make_ascendc_rms_norm_rope_scatter(x, weight, sin, cos, cache,
                                                slots.reshape(-1), rms_eps=eps)
        return cache

    def make_rms_norm(self, x, weight, eps):
        y = tensor(x.shape, x.dtype)
        super().make_ascendc_rms_norm(x, weight, y, rms_eps=eps)
        return y

    def make_add_rms_norm(self, x, residual, weight, y, r, rstd, **kwargs):
        return super().make_ascendc_add_rms_norm(x, residual, weight, y, r, rstd, **kwargs)

    def make_layer_norm_v4(self, x, normalized_shape, weight, bias, eps):
        y = tensor(x.shape, x.dtype)
        mean, rstd = (tensor((x.shape[0], 1), torch.float32) for _ in range(2))
        super().make_ascendc_layer_norm_v4_a5(x, normalized_shape, weight, bias,
                                           y, mean, rstd, eps=eps)
        return y, mean, rstd

    def make_matmul(self, x, weight, output, **kwargs):
        return super().make_ascendc_matmul(x, weight, output, **kwargs)

    def make_matmul_colmajor(self, x, weight, output=None, **kwargs):
        if output is None:
            output = tensor((x.shape[0], weight.shape[0]), torch.bfloat16)
        # blockrt's matmul_colmajor records matmul_lmheadA5, including
        # Indexer projections. Keep the original [N,K] storage unchanged.
        super().make_ascendc_matmul_lmhead(x, weight, output, **kwargs)
        return output

    make_linear = make_matmul_colmajor

    def make_matmul_lmhead(self, x, weight, output, **kwargs):
        return super().make_ascendc_matmul_lmhead(x, weight, output, **kwargs)

    def make_matmul_mxfp8(self, x, weight, xs, ws, output, **kwargs):
        method = (
            super().make_ascendc_matmulA5_fp8
            if os.environ.get("MK_USE_MATMULA5_FP8", "0") == "1"
            else super().make_ascendc_matmul_mxfp8
        )
        return method(
            x, weight, xs.reshape(x.shape[0], -1),
            ws.reshape(output.shape[1], -1), output, **kwargs)

    def make_matmulA5_fp8(self, x, weight, xs, ws, output, **kwargs):
        return super().make_ascendc_matmulA5_fp8(
            x, weight, xs.reshape(x.shape[0], -1),
            ws.reshape(output.shape[1], -1), output, **kwargs)

    def make_matmul_mxfp8_colmajor(self, x, weight, xs, ws, output, **kwargs):
        return super().make_ascendc_matmul_mxfp8_colmajor(
            x, weight, xs.reshape(x.shape[0], -1),
            ws.reshape(output.shape[1], -1), output, **kwargs)

    def make_matmul_rope(self, x, weight, sin, cos, **kwargs):
        if x.dtype != torch.float32:
            raise ValueError("reference MatmulRoPE requires the FP32 Q-B output")
        y = tensor((x.shape[0], weight.shape[0], weight.shape[2] + sin.shape[1]), weight.dtype)
        scratch = tensor((x.shape[0], weight.shape[0] * weight.shape[1]), torch.bfloat16)
        super().make_ascendc_matmul_rope(x, weight, sin, cos, y, scratch, **kwargs)
        return y

    def make_matmul_transpose(self, x, weight, **kwargs):
        y = tensor((x.shape[0], weight.shape[0], weight.shape[-1]), x.dtype)
        super().make_ascendc_matmul_transpose(x, weight, y, **kwargs)
        return y.reshape(x.shape[0], -1)

    def make_router_projection(self, x, weight):
        if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
            raise ValueError("reference router requires BF16 activations and BF16 weights; output is FP32")
        y = tensor((x.shape[0], weight.shape[0]), torch.float32)
        super().make_ascendc_matmul_f32_bf16(x, weight, y)
        return y

    def make_indexer_rope(self, positions, query, key, cache):
        qo, ko = tensor(query.shape, query.dtype), tensor(key.shape, key.dtype)
        super().make_ascendc_indexer_rope(
            positions, query.reshape(query.shape[0], -1), key.reshape(key.shape[0], -1),
            cache, qo.reshape(qo.shape[0], -1), ko.reshape(ko.shape[0], -1))
        return qo, ko

    def make_scatter_update(self, data, indices, updates):
        width = _product(data.shape[2:]) if data.ndim > 2 else data.shape[-1]
        source = data.reshape(-1, width)
        super().make_ascendc_scatter_update(source, indices.reshape(-1, 1),
                                          updates.reshape(-1, width))
        return data

    def make_silu_mul_up(self, x, output, **kwargs):
        return super().make_ascendc_swiglu_forward_2d(
            x, tensor((1,), torch.int32, value=0), output, **kwargs)

    def make_swiglu(self, x, **kwargs):
        y = tensor((x.shape[0], x.shape[1] // 2), x.dtype)
        super().make_ascendc_swiglu_forward_2d(
            x, tensor((1,), torch.int32, value=0), y, **kwargs)
        return y

    def make_add(self, x, other, output, **kwargs):
        return super().make_ascendc_add(x, other, output, **kwargs)

    def make_abs(self, x, output, **kwargs):
        super().make_ascendc_abs(x.reshape(1, -1), output.reshape(1, -1), **kwargs)
        return output

    def make_moe_gating_topk(self, logits, bias, scratch, *, norm_type=1,
                            routed_scaling_factor=1.0, **kwargs):
        # These are fixed by the reference kernel, rather than configurable
        # AscendC builder attributes. Reject unsupported model semantics.
        if norm_type != 1 or routed_scaling_factor != 1.0:
            raise NotImplementedError(
                "reference GLM gating uses sigmoid and unscaled top-k weights")
        k = int(kwargs.pop("k", 8))
        y = tensor((logits.shape[0], k), torch.float32)
        ids = tensor(y.shape, torch.int32)
        out = tensor(logits.shape, torch.float32)
        super().make_ascendc_moe_gating_topk(logits, bias, scratch, y, ids, out, k=k, **kwargs)
        return y, ids, out

    def make_moe_sort_expertidx_and_token_count(self, *args, **kwargs):
        return super().make_ascendc_moe_sort_expertidx_and_token_count(*args, **kwargs)

    def make_moe_init_routing_v3(
        self, x, expert_idx, expanded_row_idx, sort_expert_and_token_count,
        expanded_x, expanded_scale, **kwargs,
    ):
        """Register the native six-port gather/quantization op and return its ID."""
        return super().make_ascendc_moe_init_routing_v3(
            x, expert_idx, expanded_row_idx, sort_expert_and_token_count,
            expanded_x, expanded_scale, **kwargs)

    def make_moe_metadata_exchange(self, *args, **kwargs):
        """Native EP cumsum all-to-all; no TD provider exists."""
        return super().make_ascendc_moe_metadata_exchange(*args, **kwargs)

    def make_moe_dispatch(self, *args, **kwargs):
        """Native EP dispatch; no TD provider exists."""
        return super().make_ascendc_moe_dispatch(*args, **kwargs)

    def make_moe_combine(self, *args, **kwargs):
        """Native EP combine; no TD provider exists."""
        return super().make_ascendc_moe_combine(*args, **kwargs)

    def _supports_moe_expert_n_tiles_common(self, x, weight, xs, ws) -> tuple[bool, str | None, int, int]:
        if int(weight.shape[0]) <= 1:
            return False, "single_group_dense", 0, 0
        max_m = moe_n_tiles_max_m()
        if x.ndim != 2 or int(x.shape[0]) <= 0 or int(x.shape[0]) > max_m:
            return False, f"unsupported_M={x.shape[0] if x.ndim >= 1 else None}(max={max_m})", 0, 0
        if x.dtype != torch.float8_e4m3fn:
            return False, f"unsupported_x_dtype={x.dtype}", 0, 0
        if weight.ndim != 5 or list(weight.shape[-2:]) != [16, 32] or weight.dtype != torch.uint8:
            return False, "unsupported_weight_layout", 0, 0
        if xs.dtype != torch.uint8 or ws.dtype != torch.uint8:
            return False, "unsupported_scale_dtype", 0, 0
        return True, None, int(weight.shape[2]) * 16, int(weight.shape[1]) * 64

    def _supports_down_expert_n_tiles(self, x, weight, xs, ws, block_n: int) -> tuple[bool, str | None]:
        ok, reason, n_dim, k_dim = self._supports_moe_expert_n_tiles_common(x, weight, xs, ws)
        if not ok:
            return False, reason
        if n_dim <= 0 or (n_dim % 16) != 0 or k_dim <= 0 or (k_dim % 32) != 0:
            return False, f"unaligned_shape(N={n_dim},K={k_dim})"
        if block_n <= 0 or (block_n % 16) != 0:
            return False, f"invalid_block_n={block_n}"
        return True, None

    def _plan_down_expert_n_tiles(
        self, x, weight, xs, ws, *, is_routed_moe_down: bool = False,
        token_count=None, work_domain=None, block_n=None, strict: bool = False,
    ) -> tuple[bool, int | None, str]:
        """Resolve whether native N-tiles handles this grouped down call."""
        effective_domain = (
            self._moe_down_work_domain
            if work_domain is None
            else validate_moe_down_work_domain(work_domain, name="work_domain")
        )
        if effective_domain != "expert_n_tiles":
            return False, None, "configured_whole_expert"
        if not is_routed_moe_down:
            if work_domain is not None and strict:
                raise ValueError("expert_n_tiles work domain only applies to routed MoE Down")
            return False, None, "non_routed_down"

        n_dim = int(weight.shape[2]) * 16
        env_bn = moe_down_block_n_override() if (block_n is None and self._moe_down_block_n is None) else None
        if block_n is None and self._moe_down_block_n is None and env_bn is None:
            if int(x.shape[0]) > 64 and n_dim % 1024 == 0:
                effective_block_n = 1024
            elif int(x.shape[0]) > 64 and n_dim % 512 == 0:
                effective_block_n = 512
            else:
                effective_block_n = DEFAULT_MOE_DOWN_BLOCK_N
        else:
            effective_block_n = validate_moe_down_block_n(
                block_n if block_n is not None else (
                    self._moe_down_block_n if self._moe_down_block_n is not None else env_bn
                ),
                name="block_n",
            )
        if token_count is not None and int(token_count) <= 0:
            reason = f"token_count={token_count}"
            if strict:
                raise ValueError(
                    f"expert_n_tiles requires positive token_count, got {token_count}"
                )
            return False, None, reason
        supported, reason = self._supports_down_expert_n_tiles(
            x, weight, xs, ws, effective_block_n
        )
        if not supported:
            if strict or work_domain is not None:
                raise ValueError(f"expert_n_tiles unsupported: {reason}")
            return False, None, reason
        if getattr(self, "_inactive_experts_enabled", False):
            raise ValueError(
                "expert_n_tiles is incompatible with libskip_inactive_callback.so"
            )
        return True, effective_block_n, "expert_n_tiles"

    def make_grouped_matmul_w4a8(self, x, weight, group_list, xs, ws, *,
                                 active_experts, expert_depend, expert_tile_count=None,
                                 is_routed_moe_down=False, token_count=None,
                                 work_domain=None, block_n=None, strict=False):
        y = tensor((x.shape[0], weight.shape[2] * 16), torch.bfloat16)
        ready = tensor((int(weight.shape[0]),), torch.int64)
        use_n_tiles, effective_block_n, reason = self._plan_down_expert_n_tiles(
            x, weight, xs, ws,
            is_routed_moe_down=is_routed_moe_down,
            token_count=token_count,
            work_domain=work_domain,
            block_n=block_n,
            strict=strict,
        )
        if use_n_tiles:
            workers = (
                validate_moe_expert_lanes(expert_tile_count, name="expert_tile_count")
                if expert_tile_count is not None
                else self._resolve_moe_dispatch_workers()
            )
            num_parts = moe_n_tiles_partitions(workers)
            super().make_ascendc_grouped_matmul_down_n_tiles(
                x, weight, group_list, xs, ws,
                active_experts, expert_depend, y, ready,
                dispatch_workers=workers, block_n=effective_block_n,
                num_partitions=num_parts)
            self._moe_down_selected_domains.append({
                "domain": "expert_n_tiles",
                "token_count": token_count,
                "dispatch_workers": workers,
                "num_partitions": num_parts,
                "block_n": effective_block_n,
                "n": int(weight.shape[2]) * 16,
                "k": int(weight.shape[1]) * 64,
                "entry": "tiled_grouped_matmul_down_w4a8_n_tiles",
            })
            return y, ready

        # Keep one lane contract across prefill and whole-expert steps.
        lanes = self._resolve_moe_expert_lanes(int(weight.shape[0]), explicit=expert_tile_count)
        super().make_ascendc_grouped_matmul_down(x, weight, group_list, xs, ws,
                                               active_experts, expert_depend, y, ready,
                                               expert_tile_count=lanes)
        if is_routed_moe_down:
            self._moe_down_selected_domains.append({
                "domain": "whole_expert",
                "token_count": token_count,
                "expert_tile_count": lanes,
                "reason": reason,
                "n": int(weight.shape[2]) * 16,
                "k": int(weight.shape[1]) * 64,
                "entry": "tiled_grouped_matmul_down_w4a8",
            })
        return y, ready

    def _supports_gateup_expert_n_tiles(self, x, weight, xs, ws, block_n: int) -> tuple[bool, str | None]:
        ok, reason, n_dim, k_dim = self._supports_moe_expert_n_tiles_common(x, weight, xs, ws)
        if not ok:
            return False, reason
        if not (block_n == 128 or (256 <= block_n <= 8192 and (block_n % 256) == 0)):
            return False, f"invalid_block_n={block_n}"
        required_align = 128 if block_n == 128 else 256
        if n_dim <= 0 or (n_dim % 2) != 0 or ((n_dim // 2) % required_align) != 0 or k_dim <= 0 or (k_dim % 32) != 0:
            return False, f"unaligned_shape(N={n_dim},K={k_dim},block_n={block_n})"
        return True, None

    def _plan_gateup_expert_n_tiles(
        self, x, weight, xs, ws, *, expert_tile_count=None,
        token_count=None, work_domain=None, block_n=None, strict: bool = False,
    ) -> tuple[bool, int | None, int | None, str]:
        """Resolve whether native N-tiles handles this fused gate/up call."""
        effective_domain = (
            self._moe_gateup_work_domain
            if work_domain is None
            else validate_moe_gateup_work_domain(work_domain, name="work_domain")
        )
        if effective_domain != "expert_n_tiles":
            return False, None, None, "configured_whole_expert"

        width = int(weight.shape[2]) * 16
        env_gu_bn = moe_gateup_block_n_override() if (block_n is None and self._moe_gateup_block_n is None) else None
        explicit_block_n = (
            block_n if block_n is not None
            else (self._moe_gateup_block_n if self._moe_gateup_block_n is not None else env_gu_bn)
        )
        if explicit_block_n is not None:
            effective_block_n = validate_moe_gateup_block_n(explicit_block_n, name="block_n")
        if token_count is not None and int(token_count) <= 0:
            reason = f"token_count={token_count}"
            if strict:
                raise ValueError(
                    f"expert_n_tiles requires positive token_count, got {token_count}"
                )
            return False, None, None, reason

        workers = (
            validate_moe_expert_lanes(expert_tile_count, name="expert_tile_count")
            if expert_tile_count is not None
            else self._resolve_moe_dispatch_workers()
        )
        if explicit_block_n is None:
            half_n = width // 2
            if int(x.shape[0]) > 64 and half_n % 512 == 0:
                effective_block_n = 512
            else:
                active_est = max(1, min(int(x.shape[0]), int(weight.shape[0])))
                if active_est * (half_n // 256) >= 2 * workers and (half_n % 256) == 0:
                    effective_block_n = 256
                elif half_n >= 128 and (half_n % 128) == 0:
                    effective_block_n = 128
                else:
                    effective_block_n = DEFAULT_MOE_GATEUP_BLOCK_N
        supported, reason = self._supports_gateup_expert_n_tiles(
            x, weight, xs, ws, effective_block_n
        )
        if not supported:
            if strict or work_domain is not None:
                raise ValueError(f"expert_n_tiles unsupported: {reason}")
            return False, None, None, reason
        if getattr(self, "_inactive_experts_enabled", False):
            raise ValueError(
                "expert_n_tiles is incompatible with libskip_inactive_callback.so"
            )
        return True, effective_block_n, workers, "expert_n_tiles"

    def make_grouped_matmul_gateup_swiglu_quant(self, x, weight, group_list, xs, ws,
                                                active_experts, expert_depend,
                                                expert_tile_count=None,
                                                token_count=None, work_domain=None,
                                                block_n=None, strict=False):
        width = int(weight.shape[2]) * 16
        gate_up = tensor((x.shape[0], width), torch.bfloat16)
        y = tensor((x.shape[0], width // 2), torch.float8_e4m3fn)
        scale = tensor((x.shape[0], (width // 2 + 63) // 64, 2), torch.uint8)
        origin = tensor(y.shape, torch.bfloat16)
        ready = tensor((int(weight.shape[0]),), torch.int64)

        use_n_tiles, effective_block_n, workers, reason = self._plan_gateup_expert_n_tiles(
            x, weight, xs, ws,
            expert_tile_count=expert_tile_count,
            token_count=token_count,
            work_domain=work_domain,
            block_n=block_n,
            strict=strict,
        )
        if use_n_tiles:
            num_parts = moe_n_tiles_partitions(workers)
            super().make_ascendc_grouped_matmul_gateup_swiglu_quant_n_tiles(
                x, weight, group_list, xs, ws, active_experts, expert_depend,
                gate_up, y, scale, origin, ready,
                dispatch_workers=workers, block_n=effective_block_n,
                num_partitions=num_parts)
            self._moe_gateup_selected_domains.append({
                "domain": "expert_n_tiles",
                "token_count": token_count,
                "dispatch_workers": workers,
                "num_partitions": num_parts,
                "block_n": effective_block_n,
                "n": width,
                "k": int(weight.shape[1]) * 64,
                "entry": "tiled_grouped_matmul_gateup_swiglu_w4a8_n_tiles",
            })
            return gate_up, y, scale, origin, ready

        half_n = width // 2
        if not (half_n in (64, 128) or (half_n % 256) == 0):
            raise ValueError(
                f"grouped_matmul_gateup_swiglu_quant requires (N/2) in {{64, 128}} or (N/2)%256==0, got {half_n}"
            )
        lanes = self._resolve_moe_expert_lanes(int(weight.shape[0]), explicit=expert_tile_count)
        super().make_ascendc_grouped_matmul_gateup_swiglu_quant(
            x, weight, group_list, xs, ws, active_experts, expert_depend,
            gate_up, y, scale, origin, ready, expert_tile_count=lanes)
        self._moe_gateup_selected_domains.append({
            "domain": "whole_expert",
            "token_count": token_count,
            "expert_tile_count": lanes,
            "reason": reason,
            "n": width,
            "k": int(weight.shape[1]) * 64,
            "entry": "tiled_grouped_matmul_gateup_swiglu_w4a8",
        })
        return gate_up, y, scale, origin, ready

    def make_grouped_matmul_gateup_swiglu_ub(self, x, weight, group_list, xs, ws,
                                            active_experts, expert_depend):
        width = int(weight.shape[2]) * 16
        if x.ndim != 2 or width % 128 or int(x.shape[1]) % 64:
            raise ValueError("UB gate/up requires 2D activations, K aligned to 64 and N to 128")
        gate_up = tensor((x.shape[0], width), torch.bfloat16)
        y = tensor((x.shape[0], width // 2), torch.float8_e4m3fn)
        scale = tensor((x.shape[0], width // 128, 2), torch.uint8)
        origin = tensor(y.shape, torch.bfloat16)
        ready = tensor((int(weight.shape[0]),), torch.int64)
        self._register_op(
            "ascendc_grouped_matmul_w4a8_swiglu_ub",
            [[x, weight, group_list, xs, ws, active_experts, expert_depend],
             [gate_up, y, scale, origin, ready]],
            tiling_fields={"TILE_ROWS": int(x.shape[0])},
            # All public intermediate outputs remain defined, as in Golden Dump builds.
            extra_params={"dump_intermediates": 1})
        return gate_up, y, scale, origin, ready

    def make_grouped_matmul_finalize_ub(self, x, weight, group_list, xs, ws,
                                       active_experts, expert_depend, row_map,
                                       expert_ids, routing_weights, *, skip=None, routed_scale=1.0,
                                       dump_intermediates=True):
        tokens, topk = map(int, routing_weights.shape)
        n = int(weight.shape[2]) * 16
        if (routing_weights.dtype != torch.float32 or row_map.dtype != torch.int32
                or expert_ids.dtype != torch.int32 or tuple(row_map.shape) != (tokens * topk,)
                or tuple(expert_ids.shape) != (tokens, topk)
                or tuple(x.shape)[0] != tokens * topk):
            raise ValueError("UB finalize requires matching int32 routing indices and FP32 weights")
        if skip is None:
            skip = tensor((0, n), torch.bfloat16)
        elif skip.dtype != torch.bfloat16 or tuple(skip.shape) != (tokens, n):
            raise ValueError("UB finalize skip must be BF16[tokens, hidden]")
        down = tensor((x.shape[0], n), torch.bfloat16)
        y = tensor((tokens, n), torch.bfloat16)
        self._register_op(
            "ascendc_grouped_matmul_w4a8_finalize_ub",
            [[x, weight, group_list, xs, ws, active_experts, expert_depend,
              row_map, expert_ids, routing_weights, skip], [down, y]],
            tiling_fields={"TILE_ROWS": int(x.shape[0])},
            extra_params={"dump_intermediates": int(dump_intermediates), "routed_scale": float(routed_scale)})
        return down, y

    def make_swiglu_group_quant(self, x, group_list=None, expert_depend=None,
                                expert_tile_count=None):
        if group_list is None:
            group_list = tensor((1,), torch.int64, value=x.shape[0])
            expert_depend = tensor((1,), torch.int64, value=1)
        y = tensor((x.shape[0], x.shape[1] // 2), torch.float8_e4m3fn)
        scale = tensor((x.shape[0], (y.shape[1] + 63) // 64, 2), torch.uint8)
        origin = tensor(y.shape, torch.bfloat16)
        ready = tensor((group_list.shape[0],), torch.int64)
        lanes = self._resolve_moe_expert_lanes(int(group_list.shape[0]), explicit=expert_tile_count)
        super().make_ascendc_swiglu_group_quant(
            x, group_list, expert_depend, y, scale, origin, ready,
            expert_tile_count=lanes)
        return y, scale, origin, ready

    def make_moe_finalize_routing_v2(self, x, rows, ids, scales, *, skip1=None, **kwargs):
        tokens = int(scales.shape[0])
        y = tensor((tokens, x.shape[1]), x.dtype)
        if skip1 is None:
            skip1 = tensor(y.shape, y.dtype, value=0)
        empty = tensor((0, x.shape[1]), x.dtype)
        scratch = workspace("moe_finalize", MOE_FINALIZE_WORKSPACE_BYTES)
        # Vendor ABI is an activation-typed scratch, with the same byte size.
        scratch = scratch.reinterpret(x.dtype) if isinstance(scratch, ShapeTensor) else scratch.view(x.dtype)
        kwargs.pop("moe_scale", None)
        super().make_ascendc_moe_finalize_routing_v2(
            x, rows, skip1, empty, empty, scales, ids, scratch, y,
            skip2_is_null=1, bias_is_null=1, round_routed_before_skip=1, **kwargs)
        return y

    def make_quant_lightning_indexer(self, q, key, weights, qs, ks, sq, sk, table, topk, mode):
        tokens, heads, dim = q.shape
        batches = sq.numel()
        y = tensor((batches, tokens // batches, 1, int(topk)), torch.int32)
        scratch = workspace("dsa", table.shape[1] * key.shape[1] * 24 * 16)
        super().make_ascendc_quant_lightning_indexer(
            q.reshape(batches, -1, heads, dim), key, weights.reshape(batches, -1, heads),
            qs.reshape(batches, -1, heads), ks, sq, sk, table, y, scratch,
            layout_query="BSND", layout_key="PA_BSND", sparse_count=int(topk),
            sparse_mode=int(mode), query_quant_mode=0, key_quant_mode=0,
            is_ascend_950=1, qk_dtype=6, weights_dtype=4, scale_dtype=5)
        return y.reshape(tokens, 1, int(topk))

    def make_kv_quant_sparse_flash_attention(self, q, key, value, indices, table, sq, sk, scale, mode, rope_dim):
        tokens, heads, dim = q.shape
        batches = sq.numel()
        y = tensor((batches, tokens // batches, heads, dim - int(rope_dim)), q.dtype)
        scratch = workspace("sparse_attention", 1)
        super().make_ascendc_kv_quant_sparse_flash_attention(
            q.reshape(batches, -1, heads, dim), key, value,
            indices.reshape(batches, -1, 1, indices.shape[-1]), table, sq, sk, y, scratch,
            layout_query="BSND", layout_kv="PA_BSND", scale_value=float(scale),
            sparse_mode=int(mode), query_dtype=2, key_dtype=3, output_dtype=2,
            is_ascend_950=1, attention_mode=2, key_quant_mode=2, value_quant_mode=2,
            quant_scale_repo_mode=1, tile_size=128, rope_head_dim=int(rope_dim), sparse_block_size=1)
        return y.reshape(tokens, heads, dim - int(rope_dim))

    def make_allreduce(self, x):
        if self._world_size == 1:
            return x
        self._validate_collective(x)
        if x.dtype != torch.bfloat16:
            raise ValueError("AscendC all_reduce requires BF16 input")
        output = tensor(x.shape, x.dtype)
        if self._memory_policy == "planned":
            super().make_ascendc_all_reduce(x, output)
            return output
        if x.numel() % self._world_size:
            raise ValueError("AscendC all_reduce requires equal-sized rank chunks")
        stage = tensor(x.shape, x.dtype)
        sync = tensor((256,), torch.int32, value=0)
        super().make_ascendc_all_reduce(x, output, stage, sync)
        return output

    def make_all_gather(self, x):
        if self._world_size == 1:
            return x
        self._validate_collective(x)
        output = tensor((x.shape[0], self._world_size * x.shape[1]), x.dtype)
        if self._memory_policy == "planned":
            super().make_ascendc_all_gather(x, output)
            return output
        # The vendor byte-copy kernel stores flags at offset 99 MiB.
        if x.nbytes > 99 * 1024 * 1024:
            raise ValueError("AscendC all_gather input overlaps its 99 MiB flag area")
        staging = tensor((100 * 1024 * 1024,), torch.uint8, value=0)
        rank_carrier = tensor((self._world_size,), torch.bfloat16)
        # AscendC writes token-major vocabulary columns directly.
        super().make_ascendc_all_gather(
            x, output, staging, rank_carrier=rank_carrier)
        return output

    def _validate_collective(self, x):
        if not 0 <= self._rank < self._world_size <= 8:
            raise ValueError("AscendC model collectives require 1..8 ranks and a valid rank")
        if x.ndim != 2 or any(int(n) <= 0 for n in x.shape) or not x.is_contiguous():
            raise ValueError("AscendC model collectives require nonempty contiguous 2D input")

    def make_matmul_w4a8(self, x, weight, xs, ws):
        groups = tensor((1,), torch.int64, value=x.shape[0])
        active = tensor((2,), torch.int32, value=[1, 0])
        depend = tensor((1,), torch.int64, value=1)
        y, _ = self.make_grouped_matmul_w4a8(
            x, weight, groups, xs.reshape(x.shape[0], -1, 2), ws,
            active_experts=active, expert_depend=depend, expert_tile_count=1)
        return y

    def make_equal_scalar_1d(self, x, output, *, scalar_value=0):
        if x.dtype != torch.int32:
            raise NotImplementedError("MTP equal requires INT32 positions; the native kernel cannot read INT64")
        super().make_ascendc_equal(x, scalar_value, output.view(torch.uint8))

    def make_zeros_like(self, x, output=None):
        output = output if output is not None else tensor(x.shape, x.dtype)
        super().make_ascendc_zeros_like(x, output)
        return output

    def make_select_v2(self, cond, first, second, output):
        return super().make_ascendc_select_v2(cond, first, second, output)

    def make_concat_d(self, x, other, output):
        return super().make_ascendc_concat_d(x, other, output)

    def make_arg_max_v2(self, logits, scratch, output):
        # The model facade keeps its shared scratch argument; this native
        # entry's ABI is [logits, output] and does not read that scratch.
        del scratch
        return super().make_ascendc_arg_max_v2(logits, output)

    def make_select_rows(self, x, indices):
        return self.make_index_rows(x, indices)[1]

    def make_index_rows(self, x, indices):
        if x.ndim == 3:
            return self.make_index_3d(x, indices)
        if x.ndim != 2:
            raise ValueError("MTP index requires a 2-D or 3-D source")
        return self._index_outputs(x, indices, super().make_ascendc_index)

    def make_index_3d(self, x, indices):
        if x.ndim != 3:
            raise ValueError("MTP index_3d requires a 3-D source")
        return self._index_outputs(x, indices, super().make_ascendc_index_3d)

    @staticmethod
    def _index_outputs(x, indices, register):
        if x.dtype not in (torch.bfloat16, torch.int32):
            raise NotImplementedError("MTP index data must be BF16 or INT32; INT64 data needs an unsupported cast")
        shape = (indices.numel(),) + tuple(x.shape[1:])
        selected = tensor(shape, x.dtype)
        incremented = tensor(shape, x.dtype)
        register(x, indices, incremented, selected)
        # BF16 writes only the first output. Return its alias for pure row
        # selection instead of exposing the unwritten y_before workspace.
        return (incremented, selected) if x.dtype == torch.int32 else (incremented, incremented)

    def make_scatter_update_scalar(self, buffer, step, token):
        super().make_ascendc_scatter_update_scalar(buffer, int(step), token)
        return buffer
