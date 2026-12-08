"""Prepare TA device functions and bind them to the operators in an MK graph."""

import ast
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
from pathlib import Path
import shlex
import tempfile
import textwrap
from typing import Literal

from triton.runtime.jit import JITFunction

from triton_dist.mega_kernel_ascend.core.code_generator import _generate_for_each_task
from triton_dist.mega_kernel_ascend.core.registry import registry
from triton_dist.language.extra.ascend.device_export import DeviceFunction


SIGNATURE = {"ios": "u64", "args": "u64", "tileid": "i32", "tilecnt": "i32"}


@dataclass(frozen=True)
class ExportDefinition:
    op_type: str  # Registry key, e.g. "add".
    symbol: str  # Generated wrapper name, e.g. "add_<hash>".
    compute: JITFunction  # TA compute function called by the wrapper.
    source: str  # Generated Python body of the wrapper.


def _make_export_definition(op) -> ExportDefinition | None:
    if getattr(op, "fusion", None) is not None:
        return None
    compute = registry.get_compute(op.op_type)
    # The op can also be an extern call to AscendC implementation
    # which we already have a different route for handling them
    if compute.__module__.endswith(".kernels.ascendc.ops"):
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


@dataclass(frozen=True)
class PrebuiltCall:
    function: DeviceFunction
    bind_sub_block: Literal[-1, 0, 1] = -1


def graph_signature(op_table):
    signature = []
    for op_id, op in sorted(op_table.items()):
        definition = _make_export_definition(op)
        signature.append((op_id, definition.symbol if definition else None))
    return tuple(signature)


@contextmanager
def _source(definition):
    import triton
    import triton.language as tl
    from triton.compiler import ASTSource

    # A TLA device function already has the MK ABI. Bind the tile constants
    # from the generated call directly so the frontend sees the kernel entry.
    source_type = getattr(type(definition.compute), "ASTSource", None)
    if source_type is not None:
        call = ast.parse(definition.source.strip(), mode="eval").body
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                and call.func.id == definition.compute.__name__
                and [ast.unparse(arg) for arg in call.args] == list(SIGNATURE)):
            raise ValueError(f"Expected a single MK device call for {definition.op_type}")
        constants = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
        yield source_type(definition.compute, {**SIGNATURE, **dict.fromkeys(constants, "constexpr")}, constants)
        return

    # JITFunction reads its Python source while compiling; keep it until then.
    with tempfile.TemporaryDirectory(prefix="mk-device-op-") as temporary:
        path = Path(temporary) / "op.py"
        code = (f"@triton.jit\ndef {definition.symbol}(ios, args, tileid, tilecnt):\n"
                + textwrap.indent(definition.source, "    ") + "\n")
        path.write_text(code)
        namespace = {"__name__": "_mk_device_op", "triton": triton, "tl": tl,
                     definition.compute.__name__: definition.compute}
        exec(compile(code, str(path), "exec"), namespace)
        yield ASTSource(namespace[definition.symbol], SIGNATURE)


def _compile_op(definition, directory, *, target, core, flags):
    import triton

    options = dict(flags, emit="obj", output_file=str(directory), export_symbol=definition.symbol)
    with _source(definition) as source:
        if definition.op_type in ("planned_allreduce", "planned_all_gather"):
            from triton.compiler.compiler import get_cache_invalidating_env_vars, make_backend
            from .compiler import get_tritondist

            # The standalone wrappers need the AIV helpers in their own objects.
            # TA ignores public bisheng_options, so link through its parsed options.
            backend = make_backend(target)
            parsed = backend.parse_options(dict(options, **source.parse_options()))
            runtime = Path(get_tritondist(target.arch)) / "megakernel_op.aiv.c310.bc"
            link = shlex.join(["-cce-link-aicore-ll-module", str(runtime)])
            object.__setattr__(parsed, "bisheng_options", f"{parsed.bisheng_options or ''} {link}".strip())
            library = backend.compile_device_library(source, parsed, get_cache_invalidating_env_vars())
        else:
            library = triton.compile(source, target=target, options=options)

    return DeviceFunction(library, core, target.arch)


def compile_ops(op_table, directory, *, target, options=None):
    """Collect graph specializations, compile cache misses and bind each graph op.

    TA owns the disk cache. MK binds the returned symbols to their registered cores.
    """
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    options = options or {}
    calls = {}
    functions = {}
    for op_id, task in op_table.items():
        definition = _make_export_definition(task)
        if definition is None:
            continue
        # Options and core are shared per op type within this graph. Identical
        # wrappers can therefore share one compilation and one call binding.
        if definition.symbol not in functions:
            spec = registry.get_op_mapping(task.op_type)
            flags = {
                "disable_auto_inject_block_sync": True,
                **spec.compiler_options,
                **options.get("*", {}),
                **options.get(task.op_type, {}),
            }
            functions[definition.symbol] = _compile_op(
                definition, directory, target=target, core=spec.device_core, flags=flags)
        calls[op_id] = PrebuiltCall(functions[definition.symbol])
    return calls
