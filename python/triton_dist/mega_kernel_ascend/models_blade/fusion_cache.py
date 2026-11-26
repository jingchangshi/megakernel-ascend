# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Content-addressed native fusion bitcode, independently reusable across graphs.

TD links LLVM modules before final code generation; relocatable reference .o
files cannot enter that pipeline. Compile a scalar CCE wrapper to pure/MIX .bc
instead, and resolve its child entries from the paired TD device bundle.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def fusion_key(source, contract, context, kind, toolchain_identity):
    flags = [FusionToolchain.flags(kind, mixed) for mixed in (False, True)]
    return digest(encode(("td-native-fusion-v1", source, contract, context, toolchain_identity, flags)))


def _implementation(compute):
    # JIT source and transitive dependencies participate even though the native
    # symbol's actual implementation is supplied by the hashed device bundle.
    key = getattr(compute, "cache_key", None)
    return str(key) if key is not None else inspect.getsource(getattr(compute, "fn", compute))


def native_source(program, registry):
    """Emit exactly the existing wave/CSR schedule using scalar native calls.

    An arbitrary Triton compute has no independently linkable C ABI. Such TD
    extensions retain inline fusion; all native AscendC registrations declare
    their equivalent entry explicitly. Never infer a symbol from an op name.
    """
    calls = []
    for task in program.tasks:
        spec = registry.get_op_mapping(task.op_type)
        if not spec.native_fusion_symbol:
            return None
        compute = registry.get_compute(task.op_type)
        args = "ios, args, tileid, tilecnt"
        expected = {ast.dump(ast.parse(f"{prefix}{compute.__name__}({args})"))
                    for prefix in ("", "ascendc.")}
        body = registry.get_codegen(task.op_type)(task)
        if ast.dump(ast.parse(body.strip())) not in expected:
            # A changed codegen must never be silently bypassed by the C ABI.
            return None
        calls.append((task.op_type, spec.native_fusion_symbol,
                      body.strip(), _implementation(compute)))
    s = program.schedule
    declarations = {
        f'extern "C" __aicore__ void _mlir_ciface_{symbol}(uint64_t, uint64_t, int32_t, int32_t);'
        for _, symbol, *_ in calls
    }
    # CCE force-includes its language definitions. No vendor implementation
    # headers, file-scope tiling globals or kernel-entry roots enter this TU.
    lines = ["using uint64_t = __UINT64_TYPE__;", "using int32_t = __INT32_TYPE__;", *sorted(declarations),
             'extern "C" __aicore__ void _mlir_ciface_td_mk_fusion_wait_v1(uint64_t, int32_t);',
             'extern "C" __aicore__ void _mlir_ciface_td_mk_fusion_notify_v1(uint64_t, int32_t);',
             'extern "C" __aicore__ __attribute__((noinline)) void _mlir_ciface_TD_FUSION_SYMBOL(',
             '    uint64_t ios, uint64_t args, int32_t tileid, int32_t tilecnt) {',
             f"    uint64_t sync = ios + {program.sync_slot * 8};"]
    for wave in s.waves:
        total = sum(s.counts[p] for p in wave)
        lines.append(f"    for (int32_t wave_tile = tileid; wave_tile < {total}; wave_tile += {s.workers}) {{")
        offset = 0
        for p in wave:
            count, start = s.counts[p], s.starts[p]
            _, symbol, _, _ = calls[p]
            lines += [f"        {'if' if offset == 0 else 'else if'} (wave_tile < {offset + count}) {{",
                      f"            int32_t tile = wave_tile - {offset};",
                      f"            int32_t inner = tile + {start};"]
            if not s.lane_local and any(s.targets[start:start + count]):
                lines.append("            _mlir_ciface_td_mk_fusion_wait_v1(sync, inner);")
            ios = f"ios + {program.io_offsets[p] * 8}"
            lines.append(f"            _mlir_ciface_{symbol}({ios}, args + {program.arg_offsets[p]}, tile, {count});")
            lines.append("            pipe_barrier(PIPE_ALL);")
            if not s.lane_local and s.row_ptr[start + count] != s.row_ptr[start]:
                lines.append("            _mlir_ciface_td_mk_fusion_notify_v1(sync, inner);")
            lines.append("        }")
            offset += count
        lines.append("    }")
    lines.append("}\n")
    contract = (program.cache_contract, calls, program.io_offsets, program.arg_offsets, program.sync_slot,
                program.payload.hex(), s.counts, s.starts, s.waves, s.row_ptr, s.col_idx, s.targets,
                s.workers, s.lane_local, s.kernel_type)
    return "\n".join(lines), contract


@dataclass(frozen=True)
class FusionArtifact:
    key: str
    symbol: str
    bitcodes: tuple
    cache_hit: bool


class FusionToolchain:
    """Use the same CCE bitcode flags as lib/Template/CMakeLists.txt."""
    def __init__(self):
        home = os.environ.get("ASCEND_HOME_PATH")
        selected = os.environ.get("BISHENG_TOOL") or (str(Path(home) / "bin/bisheng") if home else "bisheng")
        compiler = shutil.which(selected)
        if compiler is None:
            raise RuntimeError("native fusion requires BISHENG_TOOL or the CANN bisheng compiler")
        self.compiler = str(Path(compiler).absolute())
        version = subprocess.run([self.compiler, "--version"], check=True, capture_output=True, timeout=30).stdout
        resource = subprocess.run([self.compiler, "-print-resource-dir"], check=True,
                                  capture_output=True, text=True, timeout=30).stdout.strip()
        include = Path(resource) / "include"
        if not include.is_dir():
            raise RuntimeError("bisheng did not report an existing resource include directory")
        # Force-included CCE headers are part of this TU even without #include.
        headers = [(str(p.relative_to(include)), digest(p.read_bytes()))
                   for p in sorted(include.rglob("*")) if p.is_file()]
        self.identity = (self.compiler, digest(Path(self.compiler).read_bytes()), version.decode(errors="replace"), headers)

    @staticmethod
    def flags(kind, mixed):
        if kind not in (0, 1):
            raise ValueError("native fusion bitcode requires pure Cube or Vector phases")
        flags = ["-O2", "-x", "cce", "-emit-llvm", "-c", "--cce-auto-sync=off", "--cce-aicore-only",
                 "--cce-generic-addrspace=off", "-mllvm", "-disable-llvm-optzns", "-std=c++17",
                 "-DENABLE_PLATFORM_A5", "-DCATLASS_ARCH=3510", "--cce-enable-print",
                 "--cce-aicore-arch=dav-c310-" + ("cube" if kind == 0 else "vec")]
        if mixed:
            flags += ["-cce-enable-mix", "-mllvm", "-enable-mix=true"]
        return flags

    def compile(self, source, output, kind, mixed):
        try:
            subprocess.run([self.compiler, *self.flags(kind, mixed), str(source), "-o", str(output)],
                           check=True, capture_output=True, timeout=180)
        except subprocess.CalledProcessError as error:
            detail = (error.stderr or error.stdout or b"").decode(errors="replace")
            raise RuntimeError(f"native fusion bitcode compilation failed: {source}\n{detail}") from error


class FusionArtifactCache:
    def __init__(self, directory=None):
        if directory is None:
            home = Path(os.environ.get("TRITON_HOME", Path.home() / ".triton"))
            directory = Path(os.environ.get("TRITON_CACHE_DIR", home / "cache")) / "td_mk_fusion"
        self.directory = Path(directory).expanduser().resolve()

    def get_or_compile(self, source, contract, context, kind, toolchain):
        key = fusion_key(source, contract, context, kind, toolchain.identity)
        symbol = "td_mk_fused_" + key
        source = source.replace("TD_FUSION_SYMBOL", symbol)
        root = self.directory / key
        self.directory.mkdir(parents=True, exist_ok=True)
        # Serialize both lookup and publish; a failed or concurrent compilation
        # cannot expose one variant of an incomplete artifact pair.
        with (self.directory / (key + ".lock")).open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            # Match TD/bishengir's <stem>.<variant>.<arch>.bc convention. The
            # stem is required for pure/MIX module selection at final link.
            names = tuple("fusion." + ("mix." if mixed else "") + ("aic" if kind == 0 else "aiv") + ".c310.bc"
                          for mixed in (False, True))
            try:
                metadata = json.loads((root / "manifest.json").read_text())
                hit = (metadata["key"] == key and metadata["source"] == digest(source.encode()) and
                       (root / "fusion.cpp").read_text() == source and
                       all(digest((root / name).read_bytes()) == metadata["bitcodes"][name] for name in names))
            except (OSError, ValueError, KeyError, TypeError):
                hit = False
            if not hit:
                with tempfile.TemporaryDirectory(prefix=key + ".", dir=self.directory) as temporary:
                    stage = Path(temporary)
                    src = stage / "fusion.cpp"
                    src.write_text(source)
                    for mixed, name in zip((False, True), names):
                        toolchain.compile(src, stage / name, kind, mixed)
                        data = (stage / name).read_bytes()
                        if not data.startswith((b"BC\xc0\xde", b"\xde\xc0\x17\x0b")):
                            raise RuntimeError("native fusion compiler did not produce LLVM bitcode")
                    metadata = dict(key=key, source=digest(source.encode()),
                                    bitcodes={name: digest((stage / name).read_bytes()) for name in names})
                    (stage / "manifest.json").write_bytes(encode(metadata))
                    root.mkdir(exist_ok=True)
                    for name in ("fusion.cpp", *names, "manifest.json"):
                        os.replace(stage / name, root / name)
            return FusionArtifact(key, symbol, tuple(str(root / name) for name in names), hit)


def compile_fusions(op_table, registry, context, *, cache=None, toolchain=None):
    entries, paths, artifacts = {}, [], []
    inline = 0
    for op_id, task in sorted(op_table.items()):
        program = task.fusion
        if program is None:
            continue
        unit = native_source(program, registry)
        if unit is None:
            inline += 1
            continue
        if toolchain is None:
            toolchain = FusionToolchain()
        if cache is None:
            cache = FusionArtifactCache()
        source, contract = unit
        artifact = cache.get_or_compile(source, contract, context, program.schedule.kernel_type, toolchain)
        entries[op_id] = (artifact.symbol, "cube" if program.schedule.kernel_type == 0 else "vector")
        paths.extend(artifact.bitcodes)
        artifacts.append(dict(key=artifact.key, cache_hit=artifact.cache_hit, bitcodes=artifact.bitcodes))
    return entries, tuple(dict.fromkeys(paths)), dict(
        groups=len(artifacts), hits=sum(a["cache_hit"] for a in artifacts),
        compiles=sum(not a["cache_hit"] for a in artifacts), inline_groups=inline, artifacts=artifacts)
