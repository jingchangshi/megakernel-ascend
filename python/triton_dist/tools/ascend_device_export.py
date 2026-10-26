from pathlib import Path
from typing import Optional
import json
import tempfile
import os
import subprocess
import re

from triton._C.libtriton import ir
from triton.compiler.compiler import make_backend
from triton.runtime import driver
from triton.backends.ascend.compiler import (
  linalg_to_bin_enable_npu_compile_910_95,
)

from dataclasses import dataclass
from triton.backends.ascend.utils import _get_npucompiler_path


def _lower_device_to_mlir(
    source,
    *,
    symbol,
    output_dir,
    options=None,
    target=None,
):
    target = target or driver.active.get_current_target()
    backend = make_backend(target)

    requested = dict(options or {})
    requested["device_function"] = True
    requested["export_device"] = True
    opts = backend.parse_options(requested)

    if not getattr(opts, "export_device", False):
      raise RuntimeError("This TA build does not support export_device")

    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)

    module = source.make_ir(
      target,
      opts,
      backend.get_codegen_implementation(opts),
      backend.get_module_map(),
      context,
    )

    # Give the exported function the name expected by extern.call().
    entry = module.get_function(module.get_entry_func_name())
    builder = ir.builder(context)
    entry.set_attr(
      "sym_name",
      builder.get_string_attr(f"_mlir_ciface_{symbol}"),
    )

    metadata = {"target": target, **opts.__dict__}
    stages = {}
    backend.add_stages(stages, opts, source.language)

    if "bcmlir" not in stages:
      raise NotImplementedError("Export requires the TA Linalg pipeline")

    # Reuse TA's stages, stopping before device-binary compilation.
    for name, stage in stages.items():
      module = stage(module, metadata)

      path = out / f"{symbol}.{name}"
      if isinstance(module, bytes):
          path.write_bytes(module)
      else:
          path.write_text(str(module))

      if name == "bcmlir":
          return module, metadata, opts


def _llvm_inputs(saved, symbol):
    mixed = {core: saved / f"kernel_mix_{core}.ll" for core in ("aic", "aiv")}
    if any(path.is_file() for path in mixed.values()):
        return "mix", mixed
    # TA uses 'mix' for Cube-only kernels too; read NPUIR's final core type.
    optimized = (saved / "module.hivm.opt.mlir").read_text()
    entry = re.search(rf"func.func\s+@_mlir_ciface_{re.escape(symbol)}\([^\n]*", optimized)
    core = re.search(r"hivm.func_core_type = #hivm.func_core_type<(AIC|AIV)>", entry[0]) if entry else None
    if core is None:
        raise RuntimeError(f"Cannot determine final core type for {symbol} in {saved}")
    mode = core[1].lower()
    return mode, {mode: saved / "kernel.ll"}


def _emit_device_bitcode(mlir, metadata, opts, *, symbol, output_dir):
    if not opts.compile_on_910_95:
      raise NotImplementedError("This exporter currently supports A5")

    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    # A fresh directory prevents reusing LLVM IR from an earlier export.
    saved = Path(tempfile.mkdtemp(prefix=f"{symbol}.npuir-", dir=out))
    metadata["save_temps"] = str(saved)

    # Compile a device object and save the LLVM IR needed below.
    linalg_to_bin_enable_npu_compile_910_95(
      mlir, metadata, opts
    )

    mode, llvm_inputs = _llvm_inputs(saved, symbol)
    metadata["mix_mode"] = mode

    # Use CANN's llvm-link.
    # TODO: Not sure why the one comes with NPUIR doesn't work...
    llvm_link = (
      Path(os.environ["ASCEND_HOME_PATH"])
      / "tools/ccec_compiler/bin/llvm-link"
    )

    res = {}

    for core, origin_llvm_ir in llvm_inputs.items():
        if not origin_llvm_ir.is_file():
            raise RuntimeError(f"Missing {core} LLVM IR for mode={mode}: {origin_llvm_ir}")
        llvm_ir = origin_llvm_ir
        if mode == "mix":
            bitcode = saved / f"{symbol}_{core}.bc"
            # TA emits _mix_aic/_mix_aiv; NPUIR calls expect .cube/.vector.
            suffix = {"aic": "cube", "aiv": "vector"}[core]
            old_name = f"_mlir_ciface_{symbol}_mix_{core}"
            new_name = f"_mlir_ciface_{symbol}.{suffix}"
            text = origin_llvm_ir.read_text()
            definition = rf"^define [^\n]*@{re.escape(old_name)}\("
            if not re.search(definition, text, re.MULTILINE):
                raise RuntimeError(f"Missing mixed export definition @{old_name} in {origin_llvm_ir}")
            pattern = rf"@{re.escape(old_name)}(?![-a-zA-Z$._0-9])"
            text = re.sub(pattern, lambda _: f"@{new_name}", text)
            llvm_ir = origin_llvm_ir.with_name(f"kernel_export_{core}.ll")
            llvm_ir.write_text(text)
        else:
            bitcode = saved / f"{symbol}.bc"
            # Mixed callers use .cube/.vector even for single-core callees.
            text = origin_llvm_ir.read_text()
            name = f"_mlir_ciface_{symbol}"
            definition = re.search(rf"^define [^\n]*void @{re.escape(name)}\(([^)]*)\)", text, re.MULTILINE)
            if not definition:
                raise RuntimeError(f"Missing scalar void export definition @{name}")
            parameters = definition[1].split(",") if definition[1].strip() else []
            types = []
            for parameter in parameters:
                ty = re.match(r"\s*(i\d+|half|bfloat|float|double)\s", parameter)
                if not ty:
                    raise ValueError(f"Export aliases require scalar arguments: {parameter}")
                types.append(ty[1])
            suffix = {"aic": "cube", "aiv": "vector"}[core]
            text += f"\n@{name}.{suffix} = alias void ({', '.join(types)}), ptr @{name}\n"
            llvm_ir = origin_llvm_ir.with_name(f"kernel_export_{core}.ll")
            llvm_ir.write_text(text)

        log_name = f"llvm-link-{core}.log" if mode == "mix" else "llvm-link.log"
        with (saved / log_name).open("w") as log:
          subprocess.run(
              [str(llvm_link), str(llvm_ir), "-o", str(bitcode)],
              stdout=log,
              stderr=subprocess.STDOUT,
              check=True,
          )
        res[core] = (llvm_ir, bitcode)

    return res


@dataclass(frozen=True)
class KernelSource:
  llvm_symbol: str # Symbol called by NPUIR.
  bitcode_path: Path
  llvm_ir_path: Path
  metadata_path: Optional[Path]

@dataclass(frozen=True)
class ExportedDeviceFunction:
  mode: str
  symbol: str # Name supplied by the user.
  variants: dict[str, KernelSource]


def export_device_function(
  source,
  *,
  symbol,
  output_dir,
  options=None,
  target=None,
  write_metadata=True,
):
  """Export LLVM IR/bitcode; managed builds record metadata in index.json."""
  mlir, metadata, opts = _lower_device_to_mlir(
      source,
      symbol=symbol,
      output_dir=output_dir,
      options=options,
      target=target,
  )

  res = _emit_device_bitcode(
      mlir,
      metadata,
      opts,
      symbol=symbol,
      output_dir=output_dir,
  )

  mode = metadata["mix_mode"]
  variants = {}

  for core, (llvm_ir, bitcode) in res.items():
    if mode == "mix":
        suffix = {"aic": "cube", "aiv": "vector"}[core]
        llvm_symbol = f"_mlir_ciface_{symbol}.{suffix}"
    else:
        llvm_symbol = f"_mlir_ciface_{symbol}"
    metadata_path = bitcode.with_suffix(".json") if write_metadata else None
    if write_metadata:
      record = {
          "symbol": symbol,
          "llvm_symbol": llvm_symbol,
          "mode": mode,
          "core": core,
          "signature": source.signature,
          "constexprs": [
              {"argument_path": list(path), "value": value}
              for path, value in source.constants.items()
          ],
          "target": vars(metadata["target"]),
          "options": vars(opts),
          "bishengir_compile": _get_npucompiler_path()[0],
          "llvm_link": str(
              Path(os.environ["ASCEND_HOME_PATH"])
              / "tools/ccec_compiler/bin/llvm-link"
          ),
      }
      metadata_path.write_text(json.dumps(record, indent=2, default=str) + "\n")
    variants[core] = KernelSource(
      llvm_symbol=llvm_symbol,
      bitcode_path=bitcode,
      llvm_ir_path=llvm_ir,
      metadata_path=metadata_path,
    )

  return ExportedDeviceFunction(mode=mode, symbol=symbol, variants=variants)
