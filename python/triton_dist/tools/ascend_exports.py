"""Declare TA exports for CMake, build them, and load them for linking."""

import argparse
from dataclasses import dataclass, field
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import sys
import tempfile


@dataclass
class ExportSpec:
    fn: object
    signature: dict
    constexprs: dict = field(default_factory=dict)
    options: dict = field(default_factory=dict)
    symbol: str = None
    group: str = None

    def source(self):
        from triton.compiler import ASTSource
        source = ASTSource(self.fn, self.signature, self.constexprs)
        runtime_args = {arg for i, arg in enumerate(self.fn.arg_names) if (i,) not in source.constants}
        if set(self.signature) != runtime_args:
            raise ValueError("signature must describe exactly the non-constexpr arguments")
        scalar_types = {"i1", "i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64",
                        "fp16", "bf16", "fp32", "fp64"}
        if set(self.signature.values()) - scalar_types:
            raise ValueError("Exports currently require scalar signatures; use u64 for GM addresses")
        return source


@dataclass(frozen=True)
class DeviceFunction:
    symbol: str
    mode: str
    signature: tuple
    bitcodes: tuple
    arch: str


def _name(value):
    if not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", value):
        raise ValueError(f"Expected an identifier, got {value!r}")
    return value


def _read_record(path):
    """Validate the complete set of exported artifacts before loading it."""
    record = json.loads(path.read_text())
    if record["version"] != 3 or record["mode"] not in ("aiv", "aic", "mix"):
        raise ValueError(f"Unsupported export record: {path}")
    expected = {"aiv", "aic"} if record["mode"] == "mix" else {record["mode"]}
    if set(record["variants"]) != expected:
        raise ValueError(f"Incomplete export variants: {path}")
    for variant in record["variants"].values():
        for kind in ("bitcode", "llvm_ir"):
            artifact = path.parent / variant[kind]["path"]
            if not artifact.is_file():
                raise FileNotFoundError(artifact)
    return record


def load(name, directory=None):
    """Load a built op; never compile. Pass the result as a tl.constexpr."""
    directory = directory or os.environ.get("TRITON_ASCEND_EXPORT_DIR")
    if not directory:
        raise ValueError("Set TRITON_ASCEND_EXPORT_DIR or pass directory=")
    path = Path(directory).resolve() / _name(name) / "index.json"
    try:
        record = _read_record(path)
    except (OSError, ValueError, KeyError) as error:
        raise RuntimeError(f"Cannot load export {name!r}; rebuild target {name}: {error}") from error
    bitcodes = tuple((core, str(path.parent / variant["bitcode"]["path"]))
                     for core, variant in sorted(record["variants"].items()))
    return DeviceFunction(record["symbol"], record["mode"],
                          tuple(record["signature"]), bitcodes, record["arch"])


def load_all(directory=None):
    """Load and validate every built op in the directory."""
    directory = directory or os.environ.get("TRITON_ASCEND_EXPORT_DIR")
    if not directory or not Path(directory).is_dir():
        raise ValueError(f"Export directory does not exist: {directory}")
    functions = tuple(load(p.parent.name, directory) for p in sorted(Path(directory).glob("*/index.json")))
    if not functions:
        raise ValueError(f"No built exports in {directory}; build the export targets first")
    return functions


def append_link_options(bisheng_options, functions, *, arch=None):
    """Append -cce-link-aicore-ll-module once per selected bitcode variant."""
    seen = {}
    paths = []
    flags = shlex.split(bisheng_options or "")
    linked = {flags[i + 1] for i, flag in enumerate(flags[:-1])
              if flag == "-cce-link-aicore-ll-module"}
    for fn in functions:
        if not isinstance(fn, DeviceFunction):
            raise TypeError("Expected a loaded DeviceFunction")
        if arch is not None and fn.arch != arch:
            raise ValueError(f"{fn.symbol} targets {fn.arch}, caller targets {arch}")
        if fn.symbol in seen:
            if seen[fn.symbol] != fn:
                raise ValueError(f"Conflicting exports for symbol {fn.symbol}")
            continue
        seen[fn.symbol] = fn
        for _, path in fn.bitcodes:
            # TA forwards bisheng_options as a space-separated argument string.
            if any(c.isspace() for c in path):
                raise ValueError("Export artifact paths must not contain whitespace")
            if not Path(path).is_file():
                raise FileNotFoundError(path)
            if path not in linked:
                paths.append(f"-cce-link-aicore-ll-module {path}")
                linked.add(path)
    return " ".join([bisheng_options or "", *paths]).strip()


def link_options(*functions, options=None, target=None):
    """Add exported bitcode to the caller's compiler options."""
    from triton.compiler.compiler import make_backend
    from triton.runtime import driver
    target = target or driver.active.get_current_target()
    result = dict(options or {})
    defaults = make_backend(target).parse_options(result)
    result["bisheng_options"] = append_link_options(defaults.bisheng_options, functions, arch=target.arch)
    return result


def build(name, spec, directory, *, target=None):
    """Compile one specialization and publish its index after a successful build."""
    from triton.runtime import driver
    from triton_dist.tools.ascend_device_export import export_device_function
    name = _name(name)
    symbol = _name(spec.symbol or name)
    target = target or driver.active.get_current_target()
    source = spec.source()
    root = Path(directory).resolve() / name
    root.mkdir(parents=True, exist_ok=True)
    index = root / "index.json"
    with (root / ".lock").open("a") as lock:
        # Separate make invocations can build the same op at the same time.
        fcntl.flock(lock, fcntl.LOCK_EX)
        # Keep each build separate so existing handles retain valid bitcode paths.
        output_dir = Path(tempfile.mkdtemp(prefix="build-", dir=root))
        try:
            op = export_device_function(source, symbol=symbol, output_dir=output_dir,
                                        options=spec.options, target=target, write_metadata=False)
            variants = {}
            for core, code in op.variants.items():
                variants[core] = {
                    "llvm_symbol": code.llvm_symbol,
                    "bitcode": {"path": str(code.bitcode_path.relative_to(root))},
                    "llvm_ir": {"path": str(code.llvm_ir_path.relative_to(root))},
                }
            # Runtime argument order follows the function, not dictionary order.
            signature = [source.signature[arg] for i, arg in enumerate(source.fn.arg_names)
                         if (i,) not in source.constants]
            record = {"version": 3, "symbol": symbol, "mode": op.mode,
                      "signature": signature, "arch": target.arch, "options": spec.options,
                      "variants": variants}
            # Keep the previous index until the complete new build is ready.
            pending = root / ".index.pending"
            pending.write_text(json.dumps(record, indent=2, default=str) + "\n")
            _read_record(pending)
            pending.replace(index)
        except Exception as error:
            output = [str(error)]
            for attr in ("stdout", "stderr"):
                text = getattr(error, attr, None)
                if text:
                    output.append(text.decode(errors="replace") if isinstance(text, bytes) else text)
            (output_dir / "build-error.log").write_text("\n".join(output))
            print(f"{name}: failed; diagnostics retained in {output_dir}", file=sys.stderr)
            raise
        print(f"{name}: built ({op.mode})", flush=True)
        return load(name, directory)


def _load_manifest(path):
    """Import EXPORTS and validate its specialization and group names."""
    path = Path(path).resolve()
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("_ta_exports_manifest", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    exports = module.EXPORTS
    symbols = set()
    for name, definition in exports.items():
        _name(name)
        if not isinstance(definition, ExportSpec):
            raise TypeError(f"{name}: expected ExportSpec")
        symbol = _name(definition.symbol or name)
        if symbol in symbols:
            raise ValueError(f"Duplicate export symbol: {symbol}")
        symbols.add(symbol)
        if definition.group is not None:
            _name(definition.group)
            if definition.group in exports:
                raise ValueError(f"Export group conflicts with target: {definition.group}")
    return exports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--list-groups", action="store_true")
    parser.add_argument("--op", help="Export name or operator group; omit to build all")
    parser.add_argument("--output-dir")
    parser.add_argument("--arch")
    args = parser.parse_args()
    exports = _load_manifest(args.manifest)
    if args.list:
        print(";".join(exports))
        return
    if args.list_groups:
        groups = sorted({spec.group for spec in exports.values() if spec.group})
        print(";".join(groups))
        return
    if not args.output_dir:
        parser.error("--output-dir is required when building")
    if args.op is None:
        selected = exports
    elif args.op in exports:
        selected = {args.op: exports[args.op]}
    else:
        selected = {name: spec for name, spec in exports.items() if spec.group == args.op}
    if args.op is not None and not selected:
        parser.error(f"Unknown export {args.op!r}")
    target = None
    if args.arch:
        from triton.backends.compiler import GPUTarget
        target = GPUTarget("npu", args.arch, 0)
    for name, spec in selected.items():
        build(name, spec, args.output_dir, target=target)


if __name__ == "__main__":
    # Keep ExportSpec's class identity consistent when run with -m.
    sys.modules["triton_dist.tools.ascend_exports"] = sys.modules[__name__]
    main()
