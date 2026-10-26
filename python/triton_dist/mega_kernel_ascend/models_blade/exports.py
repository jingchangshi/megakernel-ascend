"""Build manifests and dispatch calls for independently compiled MK operators."""

import ast
from dataclasses import dataclass
import hashlib
from pathlib import Path
import textwrap
from typing import Literal

from triton.runtime.jit import JITFunction

from triton_dist.mega_kernel_ascend.core.code_generator import _generate_for_each_task
from triton_dist.mega_kernel_ascend.core.registry import registry
from triton_dist.tools.ascend_exports import DeviceFunction


SIGNATURE = {"ios": "u64", "args": "u64", "tileid": "i32", "tilecnt": "i32"}


@dataclass(frozen=True)
class ExportDefinition:
    op_type: str  # Registry key, e.g. "add".
    symbol: str  # Generated wrapper name, e.g. "add_<hash>".
    compute: JITFunction  # TA compute function called by the wrapper.
    source: str  # Generated Python body of the wrapper.


def _make_export_definition(op) -> ExportDefinition | None:
    compute = registry.get_compute(op.op_type)
    # The op can also be an extern call to AscendC implementation
    # which we already have a different route for handling them
    if compute.__module__.endswith(".kernels.ascendc.ops"):
        return None
    # Keep explicit cache maintenance in the existing inline path.
    # TODO: Make the inline/export decision explicit instead of deriving it
    # from cache_refresh_ranges.
    if op.cache_refresh_ranges:
        return None
    code = _generate_for_each_task(op)
    tree = ast.parse(code)
    code = ast.unparse(tree)
    identity = f"{compute.__module__}\n{compute.cache_key}\n{code}"
    suffix = hashlib.sha256(identity.encode()).hexdigest()[:16]
    symbol = f"{op.op_type}_{suffix}"
    return ExportDefinition(
        op_type=op.op_type,
        symbol=symbol,
        compute=compute,
        source=code,
    )

def write_manifest(op_table, path, *, options: dict[str, dict[str, object]] | None = None):
    """Write a Python manifest of the graph's unique TA operator specializations.

    CMake reads the file's EXPORTS mapping to build each specialization separately.
    Ops with explicit cache refresh keep their inline implementation.

    options maps op types to compiler option dictionaries.
    The "*" entry overrides registered operator defaults; per-op entries override
    both.
    """
    options = options or {}
    definitions: dict[str, ExportDefinition] = {}
    for op in op_table.values():
        definition = _make_export_definition(op)
        if definition is None:
            continue
        definitions[definition.symbol] = definition

    # constructing the manifests file for cmake
    lines = ["import triton", "import triton.language as tl",
             "from triton_dist.tools.ascend_exports import ExportSpec", "", "EXPORTS = {}", ""]
    imported_computes: dict[str, JITFunction] = {}
    for name, definition in sorted(definitions.items()):
        op_type = definition.op_type
        compute = definition.compute
        previous = imported_computes.get(compute.__name__)
        if previous is not None and previous is not compute:
            raise ValueError(
                f"Compute import name collision for {compute.__name__!r}: "
                f"{previous.__module__} and {compute.__module__}")
        imported_computes[compute.__name__] = compute
        source = definition.source
        spec = registry.get_op_mapping(op_type)
        flags = {
            **spec.compiler_options,  # Operator defaults, lowest priority.
            **options.get("*", {}),  # Application defaults for all exported ops.
            **options.get(op_type, {}),  # Per-op overrides, highest priority.
        }
        lines.extend([
            f"from {compute.__module__} import {compute.__name__}", "",
            "@triton.jit", f"def {name}(ios, args, tileid, tilecnt):",
            textwrap.indent(source, "    "), "",
            f"EXPORTS[{name!r}] = ExportSpec(",
            f"    {name}, {SIGNATURE!r}, options={flags!r}, group={op_type!r})", "",
        ])
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path


@dataclass(frozen=True)
class PrebuiltCall:
    function: DeviceFunction
    bind_sub_block: Literal[-1, 0, 1] = -1


def load_exported_calls(op_table, directory) -> dict[int, PrebuiltCall]:
    """Load the prebuilt function used by each graph operation."""
    from triton_dist.tools.ascend_exports import load

    handles: dict[str, DeviceFunction] = {}
    exported_calls: dict[int, PrebuiltCall] = {}

    for op_id, task in op_table.items():
        definition = _make_export_definition(task)
        if definition is None:
            continue

        symbol = definition.symbol
        if symbol not in handles:
            function = load(symbol, directory)
            if function.signature != tuple(SIGNATURE.values()):
                raise ValueError(f"{symbol}: export ABI does not match the MK task ABI")
            handles[symbol] = function

        exported_calls[op_id] = PrebuiltCall(function=handles[symbol])
    return exported_calls
