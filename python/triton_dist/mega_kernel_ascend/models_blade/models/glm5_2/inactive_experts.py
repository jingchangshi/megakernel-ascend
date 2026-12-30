"""Backward-compatible MoE skip-inactive operator contract aliases for GLM5.2."""
from ...inactive_experts import (
    _INDEPENDENT_MOE_OPS,
    has_independent_moe_tiles,
    validate_inactive_expert_ops,
)

__all__ = [
    "_INDEPENDENT_MOE_OPS",
    "has_independent_moe_tiles",
    "validate_inactive_expert_ops",
]
