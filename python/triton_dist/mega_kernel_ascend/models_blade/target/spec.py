# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""L0 physical types, device ABI constants, and explicit read-only TargetSpec."""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Literal, Sequence

ALIGNMENT = 128
SHMEM_PREFIX_BYTES = 16 * 1024 * 1024
MAX_BYTES = (1 << 63) - 1
KERNEL_ARG_COUNT = 4  # (ios, args, tile_id, tile_count)

CoreMode = Literal["aic", "aiv", "mix"]
CoreRole = Literal["aic", "aiv0", "aiv1", "mix", "pure_aiv"]


class DType(IntEnum):
    """Canonical physical data types matching the OpGraph wire ABI (0..8)."""

    FP16 = 0
    BF16 = 1
    FP32 = 2
    INT32 = 3
    INT64 = 4
    FP8_E4M3 = 5
    FP8_E8M0 = 6
    INT8 = 7
    UINT8 = 8

    @property
    def element_size(self) -> int:
        if self in (DType.FP8_E4M3, DType.FP8_E8M0, DType.INT8, DType.UINT8):
            return 1
        if self in (DType.FP16, DType.BF16):
            return 2
        if self in (DType.FP32, DType.INT32):
            return 4
        if self is DType.INT64:
            return 8
        raise ValueError(f"unsupported DType: {self!r}")

    @classmethod
    def from_any(cls, value: Any) -> "DType":
        if isinstance(value, cls):
            return value
        if isinstance(value, int) and not isinstance(value, bool):
            return cls(value)
        name = str(value).removeprefix("torch.").lower()
        if name == "float8_e4m3fnuz":
            raise ValueError("float8_e4m3fnuz is not equivalent to FP8_E4M3 (float8_e4m3fn)")
        mapping = {
            "float16": cls.FP16,
            "fp16": cls.FP16,
            "half": cls.FP16,
            "bfloat16": cls.BF16,
            "bf16": cls.BF16,
            "float32": cls.FP32,
            "fp32": cls.FP32,
            "float": cls.FP32,
            "int32": cls.INT32,
            "int": cls.INT32,
            "int64": cls.INT64,
            "long": cls.INT64,
            "float8_e4m3fn": cls.FP8_E4M3,
            "fp8_e4m3": cls.FP8_E4M3,
            "float8_e8m0fnu": cls.FP8_E8M0,
            "fp8_e8m0": cls.FP8_E8M0,
            "int8": cls.INT8,
            "uint8": cls.UINT8,
            # Wire ABI encodes bool tensors as 1-byte U8 (matches op_graph._dtype_to_enum).
            "bool": cls.UINT8,
        }
        if name not in mapping:
            raise ValueError(f"unsupported dtype: {value!r}")
        return mapping[name]


class Layout(IntEnum):
    """Canonical physical memory layout tags matching OpGraph LayoutTag (0..1)."""

    ROW_MAJOR = 0
    COL_MAJOR = 1


class MemoryPool(IntEnum):
    """Five physical storage pools matching OpGraph.h / op_graph.MemoryPool (0..4)."""

    PERSISTENT_GM = 0
    RECYCLABLE_GM = 1
    EXTERNAL = 2
    SHMEM_RECYCLABLE = 3
    SHMEM_PERSISTENT = 4


def default_strides(shape: Sequence[int], layout: Layout = Layout.ROW_MAJOR) -> tuple[int, ...]:
    """Return contiguous strides matching op_graph.TensorDesc.default_stride."""
    dims = [int(d) for d in shape]
    if any(d < 0 or d > MAX_BYTES for d in dims):
        raise ValueError(f"tensor dimensions must be nonnegative int64 values: {dims}")
    lay = Layout(layout)
    result = [0] * len(dims)
    product = 1
    order = range(len(dims) - 1, -1, -1) if lay is Layout.ROW_MAJOR else range(len(dims))
    for dim in order:
        if product > MAX_BYTES:
            raise ValueError("tensor stride overflows int64")
        result[dim] = product
        product *= dims[dim]
    return tuple(result)


@dataclass(frozen=True)
class TargetSpec:
    """Explicit, immutable physical hardware specification.

    Must always be supplied explicitly by callers (no silent device fallback or
    hardcoded core-count fallback).
    """

    name: str
    ub_bytes: int
    l1_bytes: int
    l0a_bytes: int
    l0b_bytes: int
    l0c_bytes: int
    aic_count: int
    aiv_count: int

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("TargetSpec.name must be a non-empty string")
        for field_name in (
            "ub_bytes",
            "l1_bytes",
            "l0a_bytes",
            "l0b_bytes",
            "l0c_bytes",
            "aic_count",
            "aiv_count",
        ):
            val = getattr(self, field_name)
            if type(val) is not int or val <= 0:
                raise ValueError(f"TargetSpec.{field_name} must be a positive int, got {val!r}")
        if self.aiv_count < self.aic_count:
            raise ValueError(
                f"TargetSpec.aiv_count ({self.aiv_count}) cannot be less than aic_count ({self.aic_count})"
            )

    @property
    def aiv_per_group(self) -> int:
        if self.aiv_count % self.aic_count != 0:
            raise ValueError(
                f"TargetSpec.aiv_count ({self.aiv_count}) must be a multiple of aic_count ({self.aic_count})"
            )
        return self.aiv_count // self.aic_count

    @property
    def fingerprint(self) -> str:
        return ":".join(
            str(getattr(self, field))
            for field in (
                "name",
                "ub_bytes",
                "l1_bytes",
                "l0a_bytes",
                "l0b_bytes",
                "l0c_bytes",
                "aic_count",
                "aiv_count",
            )
        )

    @classmethod
    def from_name(cls, name: str) -> "TargetSpec":
        """Resolve an explicit hardware identifier to its TargetSpec (no silent fallback)."""
        norm = str(name).strip().lower()
        if norm in ("950", "a5", "ascend950") or "950" in norm or "910d" in norm:
            return cls.ascend_950(name=str(name).strip())
        if norm in ("910b", "ascend910b") or "910b" in norm:
            return cls.ascend_910b(name=str(name).strip())
        raise ValueError(f"unknown TargetSpec hardware name: {name!r}")

    @classmethod
    def ascend_950(cls, *, aic_count: int = 28, aiv_count: int = 56, name: str = "950") -> "TargetSpec":
        """Explicit Ascend 950 (A5) physical hardware specification."""
        return cls(
            name=name,
            ub_bytes=512 * 1024,
            l1_bytes=512 * 1024,
            l0a_bytes=64 * 1024,
            l0b_bytes=64 * 1024,
            l0c_bytes=256 * 1024,
            aic_count=aic_count,
            aiv_count=aiv_count,
        )

    @classmethod
    def ascend_910b(cls, *, aic_count: int = 24, aiv_count: int = 48, name: str = "910B") -> "TargetSpec":
        """Explicit Ascend 910B physical hardware specification."""
        return cls(
            name=name,
            ub_bytes=192 * 1024,
            l1_bytes=512 * 1024,
            l0a_bytes=64 * 1024,
            l0b_bytes=64 * 1024,
            l0c_bytes=128 * 1024,
            aic_count=aic_count,
            aiv_count=aiv_count,
        )
