# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""RecBole3 RankMixer configuration for single-device inference (zero LLM concepts)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RankMixerConfig:
    """RankMixer model hyperparameters aligned with RecBole3 reference topology."""

    num_features: int = 22
    embedding_dim: int = 16
    dim_multiplier: int = 2
    num_layers: int = 2
    num_heads: int | None = None
    use_add_norm: bool = True
    ffn_multiplier: int = 4
    mix_hidden_dims: tuple[int, ...] = (256, 128, 64, 32)
    dropout: float = 0.2
    hash_size: int = 1_000_000
    name: str = "rankmixer"
    feature_columns: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.name != "rankmixer":
            raise ValueError(f"Expected rankmixer model, got {self.name!r}")
        for key in (
            "num_features",
            "embedding_dim",
            "dim_multiplier",
            "num_layers",
            "heads",
            "ffn_multiplier",
            "hash_size",
        ):
            value = getattr(self, key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} must be a positive integer, got {value!r}")
        if self.output_dim % self.heads != 0:
            raise ValueError("num_features * dim_multiplier must be divisible by num_heads")
        if self.num_features * self.hash_size > 2**31 - 1:
            raise ValueError("gather_v2 embedding row count must fit in signed int32")
        if type(self.use_add_norm) is not bool:
            raise ValueError("use_add_norm must be a bool")
        if not 0.0 <= self.dropout <= 1.0:
            raise ValueError("dropout must be in [0, 1]")
        object.__setattr__(self, "mix_hidden_dims", tuple(self.mix_hidden_dims))
        object.__setattr__(self, "feature_columns", tuple(self.feature_columns))
        if any(type(d) is not int or d <= 0 for d in self.mix_hidden_dims):
            raise ValueError("mix_hidden_dims must contain positive integer widths")
        if self.feature_columns and len(self.feature_columns) != self.num_features:
            raise ValueError("feature_columns length must match num_features")

    @property
    def output_dim(self) -> int:
        return self.num_features * self.dim_multiplier

    @property
    def hidden_dim(self) -> int:
        return self.output_dim * self.ffn_multiplier

    @property
    def heads(self) -> int:
        return self.num_features if self.num_heads is None else self.num_heads
