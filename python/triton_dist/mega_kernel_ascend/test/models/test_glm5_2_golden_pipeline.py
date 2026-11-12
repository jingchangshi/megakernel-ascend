r"""Golden/TD acceptance using one prebuilt device runtime.

python {PathTo}/Triton-distributed-ascend/python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py --layers 4 --tokens 8 --tp-size 1
python {PathTo}/Triton-distributed-ascend/python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py --layers 4 --tp-size 8 --decode-steps 2
python {PathTo}/Triton-distributed-ascend/python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py --layers 4 --tp-size 2 --mtp-steps 3

Run in the prepared NPU environment with ``MEGA_RUNTIME_HOME`` pointing to the
already built sibling megakernel runtime (defaults to ``../megakernel``).
Golden caches live in ../Golden-mega/cases/<conditions hash>; TD outputs and
logs live in ../Golden-mega/runs/<conditions hash>/<unique run>. Existing
reference sources, runtime artifacts and checkpoint shards are read only.
Golden and TD use the same runtime; no installer or runtime replacement is
performed by this pipeline.
Omitting --model-path creates one seeded random checkpoint for both loaders.
Decode replays Golden token inputs. MTP fills separate caches through the
hidden-only phase, then tests one-row recurrence with identical saved Golden
token/hidden inputs. One-step MTP compares hidden/positions, not draft tokens.
"""

import argparse
from collections import deque
from dataclasses import asdict, fields, is_dataclass, replace
import hashlib
import inspect
import json
import math
import os
import re
from pathlib import Path
import signal
import socket
import subprocess
import shutil
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[5]
TESTS = Path(__file__).resolve().parent
FORMAT = "glm52-golden-pipeline-v2"

# Direct file execution is the supported entry point.  The old shell wrapper
# used to inject this path into PYTHONPATH; keep that behavior in Python so
# both the parent and torchrun workers resolve the checkout consistently.
PYTHON_ROOT = ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))


def _bridge():
    if __package__:
        from . import glm5_2_blockrt_runner
    else:
        import glm5_2_blockrt_runner
    return glm5_2_blockrt_runner


def _random_checkpoint():
    if __package__:
        from . import glm5_2_random_checkpoint
    else:
        import glm5_2_random_checkpoint
    return glm5_2_random_checkpoint


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _parser():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False
    )
    parser.add_argument("--runtime-home", type=Path, default=None, help="megakernel source/runtime; defaults to MEGA_RUNTIME_HOME or ../megakernel")
    parser.add_argument(
        "--golden-root", "--out-dir", dest="golden_root", type=Path, default=ROOT.parent / "Golden-mega"
    )
    parser.add_argument("--actual-dir", type=Path, help="new TD run directory; default under Golden-mega/runs")
    parser.add_argument("--model-path", type=Path, help="checkpoint directory; omit to generate shared random weights")
    parser.add_argument("--random-config", type=Path, help="JSON model configuration for random weights")
    parser.add_argument("--seed", type=int, default=0, help="shared random checkpoint seed (default: 0)")
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--full-model", action="store_true")
    parser.add_argument("--tp-size", "--nproc-per-node", dest="tp_size", type=int, default=1)
    parser.add_argument("--device-id", type=int, default=0, help="first local device; ranks use consecutive devices")
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--token-id", type=int, default=1)
    parser.add_argument("--input-ids", help="JSON token list of length --tokens")
    parser.add_argument("--capacity", type=int, default=4096)
    parser.add_argument("--decode-steps", type=int, default=0)
    parser.add_argument(
        "--mtp-steps",
        type=int,
        default=0,
        help="hidden-only prefix phase followed by recurrence; 1 step has no sampled tokens",
    )
    parser.add_argument("--rope-tables", type=Path, help="BF16 .pt dictionary: sin, cos, index_rope")
    parser.add_argument("--op-backends", help="JSON TD operator routing overrides; does not change Golden")
    parser.add_argument(
        "--td",
        action="append",
        default=[],
        metavar="OP",
        help="run the named operator through TD; repeat or use comma-separated names",
    )
    parser.add_argument("--hardware", default="950")
    parser.add_argument("--scope", choices=("final", "boundaries"), default="final")
    parser.add_argument("--atol", type=float, default=0.1)
    parser.add_argument("--rtol", type=float, default=0.02)
    parser.add_argument("--timeout", "--deadline-seconds", dest="timeout", type=float, default=7200)
    parser.add_argument("--heartbeat-seconds", type=float, default=10)
    parser.add_argument(
        "--launch-timeout",
        type=float,
        default=20,
        help="TD only: seconds from regs.size() to launch OK (default: 20); 0 disables this watchdog",
    )
    parser.add_argument("--force-golden", action="store_true")
    parser.add_argument(
        "--hash-checkpoint", action="store_true", help="hash shard contents instead of size/mtime metadata"
    )
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--worker", choices=("blockrt", "td"), help=argparse.SUPPRESS)
    parser.add_argument("--case-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--result-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--reference-case", type=Path, help=argparse.SUPPRESS)
    return parser


def _validate(args, checkpoint):
    if args.tp_size not in (1, 2, 4, 8):
        raise ValueError(
            "GLM5.2 TP must be 1, 2, 4 or 8; head/weight dimensions cannot support arbitrary 3/5/6/7 ranks"
        )
    layers = int(checkpoint["num_hidden_layers"]) if args.full_model else args.layers
    if not 1 <= layers <= int(checkpoint["num_hidden_layers"]):
        raise ValueError("--layers must be within checkpoint layer count")
    for name in ("num_attention_heads", "intermediate_size", "moe_intermediate_size", "vocab_size"):
        if int(checkpoint[name]) % args.tp_size:
            raise ValueError(f"checkpoint {name} cannot divide TP={args.tp_size}")
    if args.device_id < 0 or args.device_id + args.tp_size > 8:
        raise ValueError("consecutive local devices must fit within device 0..7")
    if args.tokens < 1 or min(args.decode_steps, args.mtp_steps) < 0:
        raise ValueError("tokens must be positive; decode/MTP steps must be nonnegative")
    if args.capacity < args.tokens + max(args.decode_steps, args.mtp_steps):
        raise ValueError("--capacity is too small for prefill and appended decode/MTP tokens")
    if args.mtp_steps and int(checkpoint.get("num_nextn_predict_layers", 0)) < 1:
        raise ValueError("checkpoint has no MTP layers")
    if not all(math.isfinite(v) and v >= 0 for v in (args.atol, args.rtol)):
        raise ValueError("tolerances must be finite and nonnegative")
    if not all(math.isfinite(v) and v > 0 for v in (args.timeout, args.heartbeat_seconds)):
        raise ValueError("timeout and heartbeat interval must be finite and positive")
    if not math.isfinite(args.launch_timeout) or args.launch_timeout < 0:
        raise ValueError("--launch-timeout must be finite and nonnegative")
    ids = json.loads(args.input_ids) if args.input_ids else [args.token_id] * args.tokens
    if (
        not isinstance(ids, list)
        or len(ids) != args.tokens
        or any(type(v) is not int or not 0 <= v < int(checkpoint["vocab_size"]) for v in ids)
    ):
        raise ValueError("input IDs must be a --tokens-long JSON list inside checkpoint vocabulary")
    backends = json.loads(args.op_backends) if args.op_backends else {}
    if not isinstance(backends, dict) or any(v not in ("auto", "td", "ascendc") for v in backends.values()):
        raise ValueError("--op-backends must map operators to auto/td/ascendc")
    for item in args.td:
        for op in (part.strip() for part in item.split(",")):
            if not op:
                raise ValueError("--td operator names must not be empty")
            if op in backends and backends[op] != "td":
                raise ValueError(f"operator {op} has conflicting --td and --op-backends selection")
            backends[op] = "td"
    return layers, ids, backends


def _runtime_artifact_home(root):
    root = Path(root).resolve()
    if (root / "libaicpu_manager.so").is_file() or (root / "lib").is_dir():
        return root
    output = root / "output"
    if (output / "libaicpu_manager.so").is_file() or (output / "lib").is_dir():
        return output
    raise FileNotFoundError(f"runtime artifacts missing under {root} or {output}")


def _runtime_state(root):
    root = Path(root).resolve()
    artifact_home = _runtime_artifact_home(root)
    files = {}
    candidates = [artifact_home / "libaicpu_manager.so"]
    candidates.extend(path for path in (artifact_home / "lib").glob("*") if path.is_file() and ".so" in path.name)
    for path in candidates:
        if path.is_file():
            files[str(path.relative_to(artifact_home))] = _hash(path)
    if not files:
        raise FileNotFoundError(f"runtime artifacts missing under {root}")
    return {"root": str(root), "artifact_home": str(artifact_home), "files": files}


def _reference_state(root, runtime_home):
    files = sorted((root / "python" / "blockrt").rglob("*.py"))
    files += sorted(
        p
        for p in (root / "output").rglob("*")
        if p.is_file()
        and (".so" in p.name or p.suffix == ".o")
        and not p.is_relative_to(root / "output/aicpu_kernels_device")
    )
    revision = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    return {
        "root": str(root),
        "commit": revision.stdout.strip() if not revision.returncode else None,
        "files": {str(p.relative_to(root)): _hash(p) for p in files},
        "runtime": _runtime_state(runtime_home),
    }


def _case_state(args, checkpoint, layers, ids, cann, runtime_home):
    index_path = args.model_path / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    selected_layers = set(range(layers))
    if args.mtp_steps:
        selected_layers.update(
            range(
                int(checkpoint["num_hidden_layers"]),
                int(checkpoint["num_hidden_layers"]) + int(checkpoint["num_nextn_predict_layers"]),
            )
        )
    selected = {
        key: shard
        for key, shard in index["weight_map"].items()
        if not key.startswith("model.layers.") or int(key.split(".")[2]) in selected_layers
    }
    shards = {}
    for name in sorted(set(selected.values())):
        path = args.model_path / name
        stat = path.stat()
        shards[name] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        if args.hash_checkpoint:
            shards[name]["sha256"] = _hash(path)
    cann_files = {
        str(p.relative_to(cann)): _hash(p)
        for p in (cann / "version.info", cann / "compiler/version.info", cann / "lib64/libascendcl.so")
        if p.is_file()
    }
    return {
        "format": FORMAT,
        "layers": layers,
        "checkpoint_layers": int(checkpoint["num_hidden_layers"]),
        "tp_size": args.tp_size,
        "tokens": ids,
        "capacity": args.capacity,
        "decode_steps": args.decode_steps,
        "mtp_steps": args.mtp_steps,
        "scope": args.scope,
        "hardware": args.hardware,
        "model_path": str(args.model_path),
        "weight_source": (
            {"kind": "random", "manifest_sha256": _hash(args.model_path / "random.json")}
            if (args.model_path / "random.json").is_file()
            else {"kind": "checkpoint"}
        ),
        "checkpoint_config": _hash(args.model_path / "config.json"),
        "selected_weights": selected,
        "shards": shards,
        "rope_tables": _hash(args.rope_tables) if args.rope_tables else "default_bf16_rope",
        "reference": _reference_state(runtime_home, runtime_home),
        "cann": {"root": str(cann), "files": cann_files},
        "test_source": _hash(Path(__file__)),
        "bridge_source": _hash(TESTS / "glm5_2_blockrt_runner.py"),
    }


def _prepare_request(args, checkpoint, state, directory):
    import torch

    if args.rope_tables:
        rope = torch.load(args.rope_tables, map_location="cpu", weights_only=True)
    else:
        params = checkpoint.get("rope_parameters") or {"rope_type": "default", "rope_theta": 1000000}
        if params.get("rope_type", "default") != "default":
            raise ValueError("scaled RoPE requires --rope-tables from the reference")
        dim = int(checkpoint["qk_rope_head_dim"])
        inv = 1.0 / (float(params.get("rope_theta", 1000000)) ** (torch.arange(0, dim, 2).float() / dim))
        angles = torch.arange(args.capacity).float()[:, None] * inv[None, :]
        rope = {
            "sin": angles.sin().repeat(1, 2).bfloat16(),
            "cos": angles.cos().repeat(1, 2).bfloat16(),
            "index_rope": torch.cat((angles.cos(), angles.sin()), -1).bfloat16(),
        }
    for name in ("sin", "cos", "index_rope"):
        value = rope[name]
        if (
            value.dtype != torch.bfloat16
            or tuple(value.shape) != (args.capacity, int(checkpoint["qk_rope_head_dim"]))
            or not bool(torch.isfinite(value.float()).all())
        ):
            raise ValueError(f"{name} must be finite BF16 [capacity,rope_dim]")
    directory.mkdir(parents=True)
    _json(directory / "config.json", checkpoint)
    torch.save(
        {
            "input_ids": torch.tensor(state["tokens"], dtype=torch.int32),
            "positions": torch.arange(len(state["tokens"]), dtype=torch.int64),
            "rope": rope,
        },
        directory / "request.pt",
    )
    _json(
        directory / "state.json",
        {
            "key": _digest(state),
            "conditions": state,
            "inputs": {name: _hash(directory / name) for name in ("config.json", "request.pt")},
        },
    )


def _valid_cache(directory, key, size):
    try:
        completion = json.loads((directory / "complete.json").read_text(encoding="utf-8"))
        if completion != {"format": FORMAT, "key": key, "ranks": size}:
            return False
        state = json.loads((directory / "state.json").read_text(encoding="utf-8"))
        if state["key"] != key or _digest(state["conditions"]) != key:
            return False
        if set(state["inputs"]) != {"config.json", "request.pt"}:
            return False
        if any(_hash(directory / name) != digest for name, digest in state["inputs"].items()):
            return False
        required = {"logits", "final_hidden"}
        for step in range(state["conditions"]["decode_steps"]):
            required.update((f"decode_{step}.logits", f"decode_{step}.final_hidden"))
        if state["conditions"]["mtp_steps"]:
            required.update(("mtp_prefill_hidden", "mtp_final_hidden", "mtp_final_positions"))
            if state["conditions"]["mtp_steps"] > 1:
                required.add("mtp_tokens")
        for rank in range(size):
            root = directory / f"rank_{rank}"
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            if manifest["key"] != key or manifest["rank"] != rank:
                return False
            if not required <= set(manifest["outputs"]):
                return False
            if {p.stem for p in (root / "semantic").glob("*.pt")} != set(manifest["outputs"]):
                return False
            for name, metadata in manifest["outputs"].items():
                if _hash(root / "semantic" / f"{name}.pt") != metadata["sha256"]:
                    return False
            for name, digest in manifest.get("requests", {}).items():
                if _hash(root / name) != digest:
                    return False
            request_names = {f"decode_{step}_request.pt"
                             for step in range(state["conditions"]["decode_steps"])}
            if state["conditions"]["mtp_steps"]:
                request_names.add("mtp_request.pt")
            if request_names != set(manifest.get("requests", {})):
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _process_record(pid):
    try:
        fields = (Path("/proc") / str(pid) / "stat").read_text().rsplit(") ", 1)[1].split()
        return int(fields[1]), int(fields[19]), fields[0]  # parent, start time, state
    except (OSError, ValueError, IndexError):
        return None


def _process_descendants(parent):
    if not sys.platform.startswith("linux"):
        return {}
    records = {
        int(p.name): record
        for p in Path("/proc").iterdir()
        if p.name.isdigit() and (record := _process_record(p.name)) is not None
    }
    family = {parent}
    while True:
        children = {pid for pid, record in records.items() if record[0] in family} - family
        if not children:
            break
        family.update(children)
    return {pid: records[pid][1] for pid in family - {parent}}


def _signal_descendants(processes, sig):
    # torchrun workers may create their own sessions. A killpg of the launcher
    # then misses them; check start time before signalling a recorded PID.
    for pid, started in processes.items():
        record = _process_record(pid)
        if record is not None and record[1] == started and record[2] != "Z":
            try:
                os.kill(pid, sig)
            except ProcessLookupError:
                pass


def _run_logged(command, cwd, env, log, timeout, interval, *, launch_timeout=0):
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"[COMMAND] {json.dumps(command)}\n[LOG] {log}", flush=True)
    with log.open("w", encoding="utf-8") as output:
        child = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            start_new_session=True,
        )
        pending_launches = {}
        launch_lock = threading.Lock()

        def relay():
            for line in child.stdout:
                if launch_timeout:
                    rank = re.search(r"\[rank(\d+)\]", line)
                    key = rank[1] if rank else "worker"
                    with launch_lock:
                        # Native stdout from torchrun may have no rank prefix,
                        # or several messages may share a line. Each completed
                        # launch retires only one pending launch in that stream.
                        for event in re.finditer(r"regs\.size\(\)\s*=\s*\d+|launch OK", line):
                            if event[0].startswith("regs"):
                                pending_launches.setdefault(key, deque()).append(time.monotonic())
                            elif key in pending_launches:
                                pending_launches[key].popleft()
                                if not pending_launches[key]:
                                    del pending_launches[key]
                output.write(line)
                output.flush()
                sys.stdout.write(line)
                sys.stdout.flush()

        reader = threading.Thread(target=relay, daemon=True)
        reader.start()
        start = time.monotonic()
        finished = False
        descendants = {}
        try:
            while True:
                descendants.update(_process_descendants(child.pid))
                try:
                    wait = min(interval, max(0.01, timeout - (time.monotonic() - start)))
                    with launch_lock:
                        if pending_launches:
                            remaining = (
                                min(starts[0] for starts in pending_launches.values())
                                + launch_timeout
                                - time.monotonic()
                            )
                            wait = min(wait, max(0.01, remaining))
                    result = child.wait(timeout=wait)
                    reader.join(timeout=10)
                    if reader.is_alive():
                        raise RuntimeError(f"child exited with descendants holding its output pipe; see {log}")
                    finished = result == 0
                    return result
                except subprocess.TimeoutExpired:
                    elapsed = time.monotonic() - start
                    print(f"[HEARTBEAT] {log.stem} elapsed_s={elapsed:.1f} liveness_only=true", flush=True)
                    with launch_lock:
                        overdue = {
                            rank: len(starts)
                            for rank, starts in pending_launches.items()
                            if time.monotonic() - starts[0] >= launch_timeout
                        }
                    if overdue:
                        raise TimeoutError(
                            f"TD launch exceeded {launch_timeout}s after regs.size(); pending={overdue}; see {log}"
                        )
                    if elapsed >= timeout:
                        raise TimeoutError(f"deadline exceeded; see {log}")
        finally:
            if not finished:
                descendants.update(_process_descendants(child.pid))
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                _signal_descendants(descendants, signal.SIGTERM)
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    child.wait()
                _signal_descendants(descendants, signal.SIGKILL)
                reader.join(timeout=10)
                if reader.is_alive():
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    reader.join(timeout=10)


def _port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _worker_command(args, kind, case, result, reference=None):
    command = [sys.executable, "-u", "-B"]
    if args.tp_size > 1:
        command += [
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            f"--nproc-per-node={args.tp_size}",
            "--max-restarts=0",
        ]
    command += [
        str(Path(__file__).resolve()),
        "--worker",
        kind,
        "--case-dir",
        str(case),
        "--result-dir",
        str(result),
        "--runtime-home",
        str(args.runtime_home),
        "--model-path",
        str(args.model_path),
        "--device-id",
        str(args.device_id),
        "--hardware",
        args.hardware,
    ]
    if reference:
        command += ["--reference-case", str(reference)]
    if args.op_backends:
        command += ["--op-backends", args.op_backends]
    return command


def _worker_environment(args, kind, result):
    runtime_home = Path(args.runtime_home).resolve()
    artifact_home = _runtime_artifact_home(runtime_home)
    env = os.environ.copy()
    # Directory selection is explicit; compiler/library paths and the prepared
    # Conda environment are inherited without filtering or runtime switching.
    env.update(
        MEGA_RUNTIME_HOME=str(runtime_home),
        MEGA_KERNEL_HOME=str(artifact_home),
        MEGA_KERNEL_DIR=str(runtime_home),
    )
    inherited = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(PYTHON_ROOT) + (os.pathsep + inherited if inherited else "")
    return env


def _failure_details(path):
    """Keep the first actionable errors visible after large interleaved IR dumps."""
    details = []
    with path.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            if len(line) > 1200:
                continue
            if re.search(r"error:|(?:Runtime|Value|Assertion|NotImplemented|Compilation)Error:", line):
                line = line.strip()
                if line not in details:
                    details.append(line[:600])
                if len(details) == 6:
                    break
    return details


def _execute_workers(args, kind, case, result, reference=None):
    result.mkdir(parents=True, exist_ok=True)
    status = _run_logged(
        _worker_command(args, kind, case, result, reference),
        result if kind == "blockrt" else ROOT,
        _worker_environment(args, kind, result),
        result / f"{kind}.log",
        args.timeout,
        args.heartbeat_seconds,
        launch_timeout=getattr(args, "launch_timeout", 0) if kind == "td" else 0,
    )
    if status:
        print(
            "[FAILURE_DETAILS] " + json.dumps({"worker": kind, "errors": _failure_details(result / f"{kind}.log")}),
            flush=True,
        )
        raise RuntimeError(f"{kind} worker exit={status}; see {result / (kind + '.log')}")


def _model_args(kind, checkpoint, count, size, rank):
    if kind == "blockrt":
        from blockrt.models.glm_5_2.model_args import ModelArgsGLM5
    else:
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.model_args import ModelArgsGLM5
    args = ModelArgsGLM5()
    for key, value in checkpoint.items():
        if hasattr(args, key) and key != "mlp_quantization_plan":
            setattr(args, key, value)
    args.num_hidden_layers, args.tp_size, args.tp_rank = count, size, rank
    # The reference loader iterates dense layers independently of total layers.
    args.first_k_dense_replace = min(args.first_k_dense_replace, count)
    return args


def _model_dict(args):
    # Reference ModelArgsGLM5 is a regular class with annotated defaults;
    # TD uses a dataclass. Both must expose the same cache construction fields.
    if is_dataclass(args):
        return asdict(args)
    names = set(getattr(type(args), "__annotations__", {})) | set(vars(args))
    return {name: getattr(args, name) for name in names if not name.startswith("_")}


def _step_info(template, rope, positions, device):
    import torch

    positions = positions.to(device=device, dtype=torch.int64).reshape(-1)
    count = positions.numel()
    length = int(positions.max()) + 1
    blocks = (length + 127) // 128
    return replace(
        template,
        num_tokens=count,
        num_blocks=blocks,
        block_tables=torch.arange(blocks, dtype=torch.int32, device=device).reshape(1, blocks),
        q_seq_len=torch.tensor([count], dtype=torch.int32, device=device),
        kv_seq_len=torch.tensor([length], dtype=torch.int32, device=device),
        slot_mapping=positions.reshape(-1, 1),
        index_rope_positions=positions,
        mla_sin_cache=rope["sin"].index_select(0, positions),
        mla_cos_cache=rope["cos"].index_select(0, positions),
    )


def _mtp_request(ids, positions, hidden, logits):
    """Build a standalone model fixture, not an SGLang scheduling emulator.

    The phase tests all prefix rows and initializes independent NextN caches.
    The sequence then appends one greedy target token at the next position,
    paired with the last target hidden row. Save these inputs once so TD MTP
    errors cannot be confused with differences in target-model outputs.
    """
    import torch

    return dict(
        prefill_ids=ids.detach().cpu().clone(),
        # Golden equal/index consume INT32 in the hidden-only phase. Supply
        # that supported public dtype to both implementations, not INT64
        # storage that the native kernel would reinterpret as INT32 words.
        prefill_positions=positions.detach().to(device="cpu", dtype=torch.int32).clone(),
        prefill_hidden=hidden.detach().cpu().clone(),
        input_ids=logits[-1:].argmax(dim=-1).to(torch.int32).cpu(),
        positions=(positions[-1:] + 1).to(device="cpu", dtype=torch.int32),
        previous_hidden_states=hidden[-1:].detach().cpu().clone(),
    )


def _mtp_boundaries(kind, runner, bridge, args, count):
    """Read live Dump-build boundaries; never substitute TD data into Golden."""
    start = int(args.num_hidden_layers)
    names = dict(bridge.LAYER_BOUNDARIES)
    names.update({name: source for name, source in bridge.MOE_BOUNDARIES.items()
                  if name.startswith("mlp.gate.")})
    result = {}
    if kind == "blockrt":
        layers = runner.model.mtp_model.layers
        for offset, layer in enumerate(layers):
            source = getattr(layer.mtp_block, "_semantic_dump_tensors", None)
            if source is None:
                continue
            for suffix, name in names.items():
                value = source[name]
                if suffix in ("self_attn.value_projection", "self_attn.topk"):
                    value = value.reshape(count, -1)
                result[f"model.layers.{start + offset}.{suffix}"] = value
    else:
        for offset in range(int(args.num_nextn_predict_layers)):
            for suffix in names:
                name = f"model.layers.{start + offset}.{suffix}"
                if name in runner.last_outputs:
                    result[name] = runner.last_outputs[name]
    return result


class _ReplayInputs:
    """Caller-owned inputs for address-bound Golden and TD graph replays."""

    def __init__(self):
        self.buffers = {}

    def prepare(self, ids, positions, info):
        batch = int(getattr(info, "batch_size", None) or 1)
        count = int(ids.shape[0])
        key = (batch, count // batch, int(info.num_blocks or 0),
               int(info.mask_type or 0), count)
        if key in self.buffers:
            fixed_ids, fixed_positions, fixed_info = self.buffers[key]
            ids = self._update(fixed_ids, ids)
            positions = self._update(fixed_positions, positions)
            info = replace(fixed_info, **{
                field.name: self._update(getattr(fixed_info, field.name), getattr(info, field.name))
                for field in fields(info)
            })
        self.buffers[key] = (ids, positions, info)
        return ids, positions, info

    @classmethod
    def _update(cls, target, source):
        import torch

        if isinstance(source, torch.Tensor):
            if (not isinstance(target, torch.Tensor) or target.shape != source.shape
                    or target.dtype != source.dtype or target.device != source.device
                    or target.stride() != source.stride()):
                raise ValueError("replay input layout changed for the same graph cache key")
            if target.data_ptr() != source.data_ptr():
                target.copy_(source)
            return target
        if isinstance(source, (list, tuple)):
            if type(target) is not type(source) or len(target) != len(source):
                raise ValueError("replay input structure changed for the same graph cache key")
            return type(source)(cls._update(old, new) for old, new in zip(target, source))
        if isinstance(source, dict):
            if not isinstance(target, dict) or target.keys() != source.keys():
                raise ValueError("replay input mapping changed for the same graph cache key")
            return {key: cls._update(target[key], value) for key, value in source.items()}
        return source


def _mtp_weight_loader(kind):
    """Require a public MTP contract, without replacing loader internals."""
    if kind == "blockrt":
        from blockrt.models.glm_5_2.weight_loader import load_glm5_2_weights
    else:
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.weight_loader import load_glm5_2_weights
    if "include_mtp" not in inspect.signature(load_glm5_2_weights).parameters:
        raise NotImplementedError(
            "Golden's public checkpoint loader has no include_mtp interface; "
            "MTP acceptance requires a public MTP weight-loading entry point. "
            "The pipeline no longer replaces WeightLoader or remaps layers."
        )
    return load_glm5_2_weights


def _mtp_weights(kind, args, checkpoint, device):
    return _mtp_weight_loader(kind)(
        str(checkpoint), args, device=device, tp_size=args.tp_size,
        tp_rank=args.tp_rank, include_mtp=True,
    )


def _save_outputs(root, key, rank, outputs, requests):
    import torch

    semantic = root / "semantic"
    semantic.mkdir(parents=True, exist_ok=True)
    metadata = {}
    for name, value in outputs.items():
        observed = value.detach().cpu()
        if not bool(torch.isfinite(observed.float()).all()):
            raise AssertionError(f"nonfinite {name}")
        path = semantic / f"{name}.pt"
        torch.save(observed, path)
        metadata[name] = {"shape": list(observed.shape), "dtype": str(observed.dtype), "sha256": _hash(path)}
    manifest = {
        "key": key,
        "rank": rank,
        "outputs": metadata,
        "requests": {name: _hash(root / name) for name in requests},
    }
    _json(root / "manifest.json", manifest)

def _worker(args):
    source = args.runtime_home if args.worker == "blockrt" else ROOT
    sys.path.insert(0, str(source / "python"))
    import torch
    import torch_npu
    import torch.distributed as dist

    bridge = _bridge()
    rank, size = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    state = json.loads((args.case_dir / "state.json").read_text(encoding="utf-8"))
    conditions, key = state["conditions"], state["key"]
    if size != conditions["tp_size"]:
        raise ValueError("worker WORLD_SIZE differs from cached request")
    device_id = args.device_id + int(os.environ.get("LOCAL_RANK", 0))
    device = f"npu:{device_id}"
    torch.npu.set_device(device_id)
    output = args.result_dir / f"rank_{rank}"
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = json.loads((args.case_dir / "config.json").read_text(encoding="utf-8"))
    request = torch.load(args.case_dir / "request.pt", map_location="cpu", weights_only=True)
    device_rope = {name: value.to(device) for name, value in request["rope"].items()}
    kind = args.worker
    model_args = _model_args(kind, checkpoint, conditions["layers"], size, rank)
    if kind == "blockrt":
        import blockrt
        import ascendmk_dp
        import ascendmk_rt
        from blockrt.ops.ascendc import blockrt_ops
        from blockrt.models.glm_5_2.glm5_2 import Glm52MegaKernel
        from blockrt.models.glm_5_2.model_args import ForwardBatchInfo
        from blockrt.models.glm_5_2.weight_loader import load_glm5_2_weights

        runtime_lib = _runtime_artifact_home(args.runtime_home) / "lib"
        for module in (ascendmk_dp, ascendmk_rt, blockrt_ops):
            if not Path(module.__file__).resolve().is_relative_to(runtime_lib):
                raise RuntimeError(f"wrong reference host module: {module.__file__}")
        if not Path(blockrt.__file__).resolve().is_relative_to(args.runtime_home / "python"):
            raise RuntimeError("wrong BlockRT source")
        if conditions["scope"] == "boundaries" and not getattr(ascendmk_rt, "TENSOR_DUMP_ENABLED", False):
            raise RuntimeError("--scope boundaries requires reference built with -p A5 -t Dump")
    else:
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.runtime import Glm52Runtime
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.model_args import ForwardBatchInfo
    if conditions["mtp_steps"]:
        _mtp_weight_loader(kind)
    dist.init_process_group(
        "hccl", init_method="env://" if size > 1 else f"tcp://127.0.0.1:{_port()}", rank=rank, world_size=size
    )
    model = draft_runner = None
    shmem_initialized = False
    try:
        if kind == "blockrt":
            if size > 1:
                from blockrt.dist.utils import init_shemm

                init_shemm(rank, size)
                shmem_initialized = True
            weights = load_glm5_2_weights(str(args.model_path), model_args, device=device, tp_size=size, tp_rank=rank)
            model = Glm52MegaKernel(model_args, weights, tp_size=size, tp_rank=rank)
        else:
            model = Glm52Runtime.from_checkpoint(
                str(args.model_path),
                layers=conditions["layers"],
                tp_size=size,
                tp_rank=rank,
                device=device,
                hardware=args.hardware,
                capacity=conditions["capacity"],
                rope_tables=request["rope"],
                op_backends=json.loads(args.op_backends) if args.op_backends else None,
                export_root=output / "exports",
            )
        batch_request = {
            "input_ids": request["input_ids"],
            "positions": request["positions"],
            "sin": request["rope"]["sin"],
            "cos": request["rope"]["cos"],
            "index_rope": request["rope"]["index_rope"],
        }
        config = _model_dict(model_args)
        info, ids, positions = bridge._batch(config, batch_request, ForwardBatchInfo, device)
        outputs, requests = {}, []
        replay_inputs = _ReplayInputs()
        mtp_request = None
        for step in range(conditions["decode_steps"] + 1):
            prefix = "" if step == 0 else f"decode_{step - 1}."
            if step:
                if kind == "blockrt":
                    ids = logits[-1:].argmax(dim=-1).to(torch.int32)
                    positions = torch.tensor([len(conditions["tokens"]) + step - 1], dtype=torch.int64, device=device)
                else:
                    saved = torch.load(
                        args.reference_case / f"rank_{rank}/decode_{step - 1}_request.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                    ids, positions = saved["input_ids"].to(device), saved["positions"].to(device)
                info = _step_info(info, device_rope, positions, device)
                name = f"decode_{step - 1}_request.pt"
                torch.save({"input_ids": ids.cpu(), "positions": positions.cpu()}, output / name)
                requests.append(name)
            ids, positions, info = replay_inputs.prepare(ids, positions, info)
            print(f"[FORWARD] kind={kind} rank={rank}/{size} phase={prefix or 'prefill'}", flush=True)
            retain_storage = conditions["scope"] == "boundaries"
            graph_dump = output / f"{prefix or 'prefill'}graphs" if retain_storage else None
            with torch.no_grad():
                logits = (
                    model.forward(info, ids, positions, None, None)
                    if kind == "blockrt"
                    else model.forward(ids, positions, info=info, dump_dir=graph_dump)
                )
            torch.npu.synchronize()
            hidden = model.last_hidden_states if kind == "blockrt" else model.last_outputs["final_hidden"]
            outputs[prefix + "logits"], outputs[prefix + "final_hidden"] = logits.detach().cpu(), hidden.detach().cpu()
            if not step:
                if conditions["mtp_steps"]:
                    if kind == "blockrt":
                        mtp_request = _mtp_request(ids, positions, hidden, logits)
                    else:
                        mtp_request = torch.load(
                            args.reference_case / f"rank_{rank}/mtp_request.pt",
                            map_location="cpu", weights_only=True)
                    torch.save(mtp_request, output / "mtp_request.pt")
                    requests.append("mtp_request.pt")
            if conditions["scope"] == "boundaries":
                boundaries = (
                    bridge._semantic_tensors(model, {**config, "_tokens": ids.numel()})
                    if kind == "blockrt"
                    else model.last_outputs
                )
                outputs.update({prefix + name: value.detach().cpu() for name, value in boundaries.items()})
        if conditions["mtp_steps"]:
            mtp_args = _model_args(kind, checkpoint, conditions["checkpoint_layers"], size, rank)
            mtp_weights = _mtp_weights(kind, mtp_args, args.model_path, device)
            mtp_config = _model_dict(mtp_args)
            # Allocate only NextN caches; prepend empty slots for original
            # checkpoint layer indices, never reuse target-model cache storage.
            mtp_config["num_hidden_layers"] = mtp_args.num_nextn_predict_layers
            first, _, _ = bridge._batch(mtp_config, batch_request, ForwardBatchInfo, device)
            for name in ("k_cache", "v_cache", "index_k_buffer", "index_k_scale_buffer"):
                setattr(first, name, [None] * mtp_args.num_hidden_layers + list(getattr(first, name)))
            if kind == "blockrt":
                from blockrt.models.glm_5_2.glm5_2 import Glm52MTPMegaKernel

                mtp_weights["model.embed_tokens.weight"] = weights["model.embed_tokens.weight"]
                draft_model = Glm52MTPMegaKernel(mtp_args, mtp_weights, tp_size=size, tp_rank=rank)
                # Use only the public MTP facade.  Graph construction,
                # callback selection, workspace preparation and cache
                # ownership belong to Glm52MTPMegaKernel.
                draft_runner = draft_model
            else:
                # Share the target's prepared parameter storage and symmetric
                # allocator; use full checkpoint indices only for MTP capture.
                draft_runner = model
                model.mtp_load_weights(mtp_weights, model_args=mtp_args)
            fixture = {name: value.to(device).contiguous() for name, value in mtp_request.items()}
            first = _step_info(first, device_rope, fixture["prefill_positions"], device)
            print(f"[MTP_PHASE] kind={kind} rank={rank} rows={fixture['prefill_ids'].numel()}", flush=True)
            phase_options = ({"dump_dir": output / "mtp_prefill_graphs"}
                             if kind == "td" and retain_storage else {})
            with torch.no_grad():
                phase = draft_runner.forward_mtp_phase(
                    "mtp_prefill", first, fixture["prefill_ids"],
                    fixture["prefill_positions"], fixture["prefill_hidden"], **phase_options)
            torch.npu.synchronize()
            # A following graph may reuse temporaries: snapshot phase output
            # before launching the recurrent graph.
            outputs["mtp_prefill_hidden"] = phase.hidden_states.detach().cpu()
            if retain_storage:
                for offset in range(int(mtp_args.num_nextn_predict_layers)):
                    layer = int(mtp_args.num_hidden_layers) + offset
                    outputs[f"mtp_prefill.model.layers.{layer}.kv_cache_bytes"] = (
                        first.k_cache[layer].view(torch.uint8).detach().cpu().clone())
                outputs.update({"mtp_prefill." + name: value.detach().cpu()
                                for name, value in _mtp_boundaries(
                                    kind, draft_runner, bridge, mtp_args,
                                    fixture["prefill_ids"].numel()).items()})
            first_decode = _step_info(first, device_rope, fixture["positions"], device)
            later = tuple(
                _step_info(first, device_rope, fixture["positions"] + step, device)
                for step in range(1, conditions["mtp_steps"])
            )
            print(f"[MTP_SEQUENCE] kind={kind} rank={rank} rows=1 steps={conditions['mtp_steps']}", flush=True)
            sequence_options = ({"dump_dir": output / "mtp_sequence_graphs"}
                                if kind == "td" and retain_storage else {})
            with torch.no_grad():
                draft = draft_runner.forward_mtp_sequence(
                    "mtp_decode", first_decode, fixture["input_ids"], fixture["positions"],
                    fixture["previous_hidden_states"], conditions["mtp_steps"],
                    next_batch_infos=later, **sequence_options)
            torch.npu.synchronize()
            if retain_storage:
                for offset in range(int(mtp_args.num_nextn_predict_layers)):
                    layer = int(mtp_args.num_hidden_layers) + offset
                    outputs[f"mtp_sequence.model.layers.{layer}.kv_cache_bytes"] = (
                        first.k_cache[layer].view(torch.uint8).detach().cpu().clone())
                outputs["mtp_sequence.attention.q_seq_len"] = first_decode.q_seq_len.detach().cpu().clone()
                outputs["mtp_sequence.attention.kv_seq_len"] = first_decode.kv_seq_len.detach().cpu().clone()
                outputs["mtp_sequence.attention.block_tables"] = first_decode.block_tables.detach().cpu().clone()
            if retain_storage:
                outputs.update({"mtp_sequence." + name: value.detach().cpu()
                                for name, value in _mtp_boundaries(
                                    kind, draft_runner, bridge, mtp_args, 1).items()})
            outputs.update(
                mtp_final_hidden=draft.final_hidden_states,
                mtp_final_positions=draft.final_positions,
            )
            # BlockRT's one-step API is hidden-only; token_ids is an unwritten
            # placeholder, so treating it as a numerical output is invalid.
            if conditions["mtp_steps"] > 1:
                outputs["mtp_tokens"] = draft.token_ids
            if draft.first_topk_indices is not None:
                outputs["mtp_first_topk"] = draft.first_topk_indices.reshape(1, 1, -1)
            if draft.step_logits is not None:
                outputs.update({f"mtp_logits_{step}": value
                                for step, value in enumerate(draft.step_logits)})
        _save_outputs(output, key, rank, outputs, requests)
        print(f"[OUTPUT_DONE] kind={kind} rank={rank} tensors={len(outputs)} output={output}", flush=True)
    finally:
        if kind == "blockrt":
            if draft_runner is not None:
                draft_runner.close()
            if model is not None:
                model.clear_graph_cache()
            if shmem_initialized:
                import shmem

                shmem.aclshmem_finalize()
        elif model is not None:
            model.close()
        dist.destroy_process_group()


def _compare_runs(actual, golden, key, size, atol, rtol):
    import torch
    from triton_dist.mega_kernel_ascend.test.models.compare_glm5_2_outputs import compare_directories

    summaries = []
    for rank in range(size):
        root, reference = actual / f"rank_{rank}", golden / f"rank_{rank}"
        expected = json.loads((reference / "manifest.json").read_text(encoding="utf-8"))
        observed = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if expected["key"] != key or observed["key"] != key or expected["rank"] != rank or observed["rank"] != rank:
            raise ValueError("comparison request/cache identities differ")
        if expected.get("requests", {}).keys() != observed.get("requests", {}).keys():
            raise ValueError(f"rank {rank}: TD and Golden request sets differ")
        for name in expected.get("requests", {}):
            reference_input = torch.load(reference / name, map_location="cpu", weights_only=True)
            actual_input = torch.load(root / name, map_location="cpu", weights_only=True)
            torch.testing.assert_close(actual_input, reference_input, atol=0, rtol=0)
        failure = None
        try:
            rows = compare_directories(root / "semantic", reference / "semantic", atol=atol, rtol=rtol)
        except AssertionError as error:
            failure = str(error)
            rows = json.loads((root / "semantic/comparison.json").read_text(encoding="utf-8"))
        for row in rows:
            if not row.get("dtype_match", False):
                row.update(passed=False, dtype_error="TD and BlockRT dtypes differ")
        _json(root / "comparison.json", rows)
        summaries.append(
            {
                "rank": rank,
                "checked": len(rows),
                "failed": sum(not row["passed"] for row in rows),
                "error": failure,
                "report": str(root / "comparison.json"),
            }
        )
    report = {
        "key": key,
        "golden": str(golden),
        "actual": str(actual),
        "atol": atol,
        "rtol": rtol,
        "passed": all(row["failed"] == 0 for row in summaries),
        "ranks": summaries,
    }
    _json(actual / "comparison.json", report)
    print(f"[{'PASS' if report['passed'] else 'FAIL'}] TP={size} report={actual / 'comparison.json'}", flush=True)
    if not report["passed"]:
        raise AssertionError(f"precision comparison failed; see {actual / 'comparison.json'}")


def _check_artifact_location(path, *protected):
    path = path.resolve()
    checkout = ROOT.resolve()
    if checkout.is_relative_to(path) or path.is_relative_to(checkout) and not path.is_relative_to(checkout / ".cache"):
        raise ValueError(f"outputs inside the TD checkout must be under {checkout / '.cache'}")
    for root in protected:
        root = root.resolve()
        if path.is_relative_to(root) or root.is_relative_to(path):
            raise ValueError(f"output directory must be separate from {root}")


def main(argv=None):
    args = _parser().parse_args(argv)
    args.golden_root = args.golden_root.resolve()
    if args.model_path is not None:
        args.model_path = args.model_path.resolve()
        if args.random_config is not None:
            raise ValueError("--random-config cannot be combined with --model-path")
    if args.runtime_home is None:
        args.runtime_home = Path(
            os.environ.get("MEGA_RUNTIME_HOME", str(ROOT.parent / "megakernel"))
        )
    args.runtime_home = args.runtime_home.resolve()
    if args.worker:
        if args.model_path is None:
            raise ValueError("worker requires the shared checkpoint selected by its parent")
        _worker(args)
        return 0
    cann_env = os.environ.get("CANN_DIR") or os.environ.get("ASCEND_HOME_PATH")
    if not cann_env:
        raise ValueError("source the prepared CANN environment first (CANN_DIR or ASCEND_HOME_PATH required)")
    cann = Path(cann_env).resolve()
    if not args.runtime_home.is_dir():
        raise FileNotFoundError(f"MEGA_RUNTIME_HOME does not exist: {args.runtime_home}")
    _runtime_state(args.runtime_home)
    if args.model_path is None:
        sys.path.insert(0, str(ROOT / "python"))
        generator = _random_checkpoint()
        config = generator.configuration(args.random_config, args.layers, args.full_model)
        if not args.mtp_steps:
            config["num_nextn_predict_layers"] = 0
        _validate(args, config)
        fixture_root = args.golden_root.with_name(args.golden_root.name + "-random-checkpoints")
        _check_artifact_location(fixture_root, ROOT, args.runtime_home, cann)
        print(f"[WEIGHTS] generating/verifying shared random checkpoint seed={args.seed}", flush=True)
        args.model_path = generator.generate(fixture_root, config, args.seed)
        print(f"[WEIGHTS] random checkpoint={args.model_path}", flush=True)
    else:
        print(f"[WEIGHTS] checkpoint={args.model_path}", flush=True)
    checkpoint = json.loads((args.model_path / "config.json").read_text(encoding="utf-8"))
    layers, ids, backends = _validate(args, checkpoint)
    args.op_backends = json.dumps(backends, sort_keys=True)
    _check_artifact_location(args.golden_root, args.model_path, args.runtime_home, cann)
    print("[GOLDEN_STATE] hashing reference artifacts and checkpoint selection", flush=True)
    state = _case_state(args, checkpoint, layers, ids, cann, args.runtime_home)
    key = _digest(state)
    golden = args.golden_root / "cases" / key
    stamp = f"{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns()}"
    run = args.actual_dir.resolve() if args.actual_dir else args.golden_root / "runs" / key / stamp
    _check_artifact_location(
        run, args.model_path, args.runtime_home, cann, args.golden_root / "cases"
    )
    run.mkdir(parents=True, exist_ok=False)
    _json(
        run / "state.json",
        {
            "key": key,
            "conditions": state,
            "td_op_backends": args.op_backends,
        },
    )
    print(
        f"[CASE] layers={layers} TP={args.tp_size} tokens={len(ids)} decode={args.decode_steps} "
        f"MTP={args.mtp_steps}\n[GOLDEN] {golden}\n[ACTUAL] {run}",
        flush=True,
    )
    hit = not args.force_golden and _valid_cache(golden, key, args.tp_size)
    print(f"[GOLDEN_CACHE] {'HIT' if hit else 'MISS'}", flush=True)
    if not hit:
        pending = args.golden_root / "cases" / (key + ".pending_" + stamp)
        _prepare_request(args, checkpoint, state, pending)
        _execute_workers(args, "blockrt", pending, pending)
        _json(pending / "complete.json", {"format": FORMAT, "key": key, "ranks": args.tp_size})
        if not _valid_cache(pending, key, args.tp_size):
            raise RuntimeError("Golden worker outputs incomplete; cache will not be published")
        if golden.exists():
            golden.rename(golden.with_name(key + ".previous_" + stamp))
        pending.rename(golden)
    if not args.generate_only:
        _execute_workers(args, "td", golden, run, reference=golden)
        _compare_runs(run, golden, key, args.tp_size, args.atol, args.rtol)
    return 0


if __name__ == "__main__":
    if hasattr(signal, "SIGTERM"):

        def terminated(*unused):
            raise KeyboardInterrupt("terminated")

        signal.signal(signal.SIGTERM, terminated)
    raise SystemExit(main())
