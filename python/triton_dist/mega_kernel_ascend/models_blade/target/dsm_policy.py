# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Single machine-readable DSM allowed-edges policy for MegaKernel Ascend."""
from __future__ import annotations

from types import MappingProxyType
from typing import Mapping, Optional

# Clean target subpackages under models_blade/ -> logical DSM layer.
# Only packages actively audited by the DSM ratchet belong here; legacy
# directories (tiling, tasks, etc.) are added only when audited/migrated.
DSM_LAYERS: Mapping[str, str] = MappingProxyType({
    "target": "L0",
    "operators": "L1-A",
    "tiling": "L1-A",
    "scheduling": "L1-B",
    "runtime": "L1-B",
    "ir": "L2-IR",
    "planning": "L2-PLAN",
    "serving": "L3",
    "models": "L4",
})

# Strict lower-triangular allowed dependency edges (caller_layer -> allowed callee layers).
# Same-layer intra-package edges are subject to intra-layer acyclic rules below.
ALLOWED_EDGES: Mapping[str, frozenset[str]] = MappingProxyType({
    "L0": frozenset(),
    "L1-A": frozenset({"L0"}),
    "L1-B": frozenset({"L0"}),
    "L2-IR": frozenset({"L0"}),
    "L2-PLAN": frozenset({"L2-IR", "L1-A", "L1-B", "L0"}),
    "L3": frozenset({"L2-IR", "L2-PLAN", "L1-B", "L0"}),
    "L4": frozenset({"L2-IR", "L2-PLAN", "L3", "L0"}),
})

# Intra-pillar restrictions (subpackage -> forbidden peer subpackages).
INTRA_LAYER_FORBIDDEN: Mapping[str, frozenset[str]] = MappingProxyType({
    "scheduling": frozenset({"runtime"}),
})

# Retired legacy modules under models_blade/ that target packages must NEVER import.
RETIRED_LEGACY_MODULES: frozenset[str] = frozenset({
    "model_builder",
    "op_builders",
    "providers",
    "engine",
    "op_registry",
    "graph_cache",
    "compile_utils",
    "compiler",
    "driver",
    "decentralized_graph",
    "decentralized_runner",
})

# Legacy core/ prefix outside models_blade/ forbidden to target packages.
FORBIDDEN_CORE_PREFIX = "core"

# Core compiler subpackages forbidden from reading os.environ / os.getenv.
NO_ENV_CORE_PACKAGES: frozenset[str] = frozenset({
    "target",
    "ir",
    "operators",
    "tiling",
    "scheduling",
    "planning",
})

TARGET_SUBPACKAGES: frozenset[str] = frozenset({
    "target",
    "ir",
    "operators",
    "tiling",
    "scheduling",
    "runtime",
    "planning",
    "serving",
})

# Native C++ extension loaders permitted to use importlib.util to load compiled .so binaries.
ALLOWED_NATIVE_EXT_LOADERS: frozenset[str] = frozenset({
    "models_blade.tiling.ops.ascendc._ext_loader",
    "models_blade.runtime.native_backend",
})

L4_MODELS_SUBPACKAGE = "models"
MEGA_KERNEL_PREFIX = "triton_dist.mega_kernel_ascend"
MODELS_BLADE_PREFIX = f"{MEGA_KERNEL_PREFIX}.models_blade"


def model_pod_for_module(module_name: str) -> Optional[str]:
    """Return the isolated pod name `<arch>` for an L4 module path."""
    prefix = MODELS_BLADE_PREFIX + "."
    if module_name.startswith(prefix):
        rel = module_name[len(prefix):]
    elif module_name.startswith("models_blade."):
        rel = module_name[len("models_blade."):]
    else:
        return None
    parts = rel.split(".")
    if len(parts) >= 2 and parts[0] == L4_MODELS_SUBPACKAGE:
        return parts[1]
    return None


def is_whitelisted_l4_module(
    module_name: str,
    pod_whitelist: Optional[Mapping[str, Optional[frozenset[str]]]] = None,
) -> bool:
    """Return True iff `module_name` belongs to an audited clean L4 pod module.

    When `pod_whitelist` is omitted, every module under `<L4>/<arch>/**` is audited.
    When a pod maps to a `frozenset[str]` of clean module stems (during migration),
    only those stems are whitelisted and all other sibling imports are denied by default.
    """
    prefix = MODELS_BLADE_PREFIX + "."
    if module_name.startswith(prefix):
        rel = module_name[len(prefix):]
    elif module_name.startswith("models_blade."):
        rel = module_name[len("models_blade."):]
    else:
        return False
    parts = rel.split(".")
    if len(parts) < 2 or parts[0] != L4_MODELS_SUBPACKAGE:
        return False
    pod = parts[1]
    if pod_whitelist is None:
        return True
    if pod not in pod_whitelist:
        return False
    allowed_stems = pod_whitelist[pod]
    if allowed_stems is None:
        return True
    if len(parts) == 2:
        return False
    return parts[2] in allowed_stems


def layer_for_module(module_name: str) -> Optional[str]:
    """Return the DSM layer name for a normalized models_blade module path."""
    prefix = MODELS_BLADE_PREFIX + "."
    if module_name.startswith(prefix):
        rel = module_name[len(prefix):]
    elif module_name.startswith("models_blade."):
        rel = module_name[len("models_blade."):]
    else:
        return None
    top = rel.split(".", 1)[0]
    return DSM_LAYERS.get(top)


def subpackage_for_module(module_name: str) -> Optional[str]:
    """Return the top-level subpackage under models_blade/ for a module path."""
    prefix = MODELS_BLADE_PREFIX + "."
    if module_name.startswith(prefix):
        rel = module_name[len(prefix):]
    elif module_name.startswith("models_blade."):
        rel = module_name[len("models_blade."):]
    else:
        return None
    return rel.split(".", 1)[0]
