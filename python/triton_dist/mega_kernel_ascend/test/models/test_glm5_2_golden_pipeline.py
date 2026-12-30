r"""Golden/TD acceptance using separately prepared reference and TD runtimes.

python {PathTo}/Triton-distributed-ascend/python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py --layers 4 --tokens 8 --tp-size 1
python {PathTo}/Triton-distributed-ascend/python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py --layers 4 --tp-size 8 --decode-steps 2
python {PathTo}/Triton-distributed-ascend/python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py --layers 4 --tp-size 2 --mtp-steps 3

``MEGA_RUNTIME_HOME`` selects the prebuilt reference runtime (defaults to
``../megakernel``). TD uses its own prepared ``MEGA_KERNEL_HOME`` and native
planned-memory driver; the reference runtime is used only by Golden workers.
Golden caches live in ../Golden-mega/cases/<conditions hash>; TD outputs and
logs live in ../Golden-mega/runs/<conditions hash>/<unique run>. Existing
reference sources, runtime artifacts and checkpoint shards are read only.
No installer or runtime replacement is performed by this pipeline.
Omitting --model-path creates one seeded random checkpoint for both loaders.
Use --random-layer-sharing to store one Dense and one MoE layer template;
MTP and individual experts stay independent. Repeated weights are synthetic
fixtures, not a real-checkpoint performance baseline.
Decode replays Golden token inputs. When MTP is enabled, each target forward
is followed by a hidden-only MTP phase and one-row recurrence, using saved
Golden token/hidden inputs. Weights are loaded before capture; target and MTP
keep separate KV caches and replay their own graphs/Sessions between rounds.
This checks model calls, not SGLang's draft acceptance/rejection policy.
One-step MTP compares hidden/positions, not draft tokens.
TD executable graphs, storage and Sessions are prepared from saved request
layouts before the first forward, without executing the model. Use
--no-precompile-dispatch to disable this startup preparation.
Console output summarizes the first comparison failure or ALLPASS, followed
by performance metrics by default. Use --no-performance to disable metric
collection, the extra prefill preparation launch and timing events. Execution
completion is still synchronized. Full worker logs remain on disk; --verbose streams
them to the console. Timings use NPU events around prepared model calls; the
first cold prefill launch is used for preparation and excluded from the Prefill metric.
They describe device execution rather than serving latency or MTP token
acceptance throughput.
Timing runs compare fresh Golden and TD measurements without management queries.
Use ``--memory-sample-seconds 0.1`` to run two additional workers that sample
driver-reported process memory at a target interval of 100 ms. Sampling is off
by default. Sampled peaks are lower bounds, and the effective interval is
limited by management-query latency.
"""

import argparse
import copy
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, fields, is_dataclass, replace
import hashlib
import io
import json
import math
import os
import re
from pathlib import Path
import signal
import socket
import subprocess
import shutil
import struct
import sys
import threading
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[5]
TESTS = Path(__file__).resolve().parent
FORMAT = "glm52-golden-pipeline-v3"
FUSED_MTP_PHASE = "mtp_fused_extend"
# Golden fused extend requires a [1, 128] block table for every step.
FUSED_MTP_PAGE_COUNT = 128
FUSED_MTP_OUTPUTS = (
    "mtp_tokens", "mtp_first_hidden", "mtp_first_topk",
    "mtp_final_hidden", "mtp_final_positions",
)
MTP_ATTENTION_BOUNDARIES = (
    "query", "indices", "block_table", "query_lengths", "kv_lengths", "latent",
)
DEFAULT_MEMORY_SAMPLE_SECONDS = 0

if __package__:
    from .glm52_kv_workload import ServingKVSchedule, serving_schedule
else:
    from glm52_kv_workload import ServingKVSchedule, serving_schedule

# Triton/distributed packages come from the installed environment.  The
# Golden blockrt worker below explicitly adds its runtime checkout instead.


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
    parser.add_argument("--random-layer-sharing", action="store_true",
                        help="reuse Dense/MoE layer payloads in random checkpoints; MTP stays independent")
    parser.add_argument("--seed", type=int, default=0, help="shared random checkpoint seed (default: 0)")
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--full-model", action="store_true")
    parser.add_argument("--tp-size", "--nproc-per-node", dest="tp_size", type=int, default=1)
    parser.add_argument(
        "--ep-size", type=int, default=1,
        help="expert parallel size; requires --tp-size 1 and one physical rank per EP rank",
    )
    parser.add_argument(
        "--disable-comm", action="store_true",
        help="run one physical rank while keeping --tp-size as the logical model TP",
    )
    parser.add_argument("--device-id", type=int, default=0, help="first local device; ranks use consecutive devices")
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--token-id", type=int, default=1)
    parser.add_argument("--input-ids", help="JSON token list of length --tokens")
    parser.add_argument("--capacity", type=int, default=6144,
                        help="usable KV token capacity, excluding reserved page zero (default: 6144)")
    parser.add_argument("--decode-steps", type=int, default=0)
    parser.add_argument("--output-tokens", type=int, default=0,
                        help="BS1 serving diagnostic: accepted output budget, not verify call count")
    parser.add_argument("--accept-length", type=int, default=6,
                        help="simulated accepted tokens including bonus per verify round")
    parser.add_argument("--kv-prefix-tokens", type=int, default=0,
                        help="synthetic live KV before first verify in --output-tokens mode; 0 uses real prefill (default)")
    parser.add_argument(
        "--verify-shaped-decode", action=argparse.BooleanOptionalAction, default=True,
        help="use an MTP verify-shaped target input (mtp_steps + 1 rows) for decode diagnostics (default: enabled)",
    )
    parser.add_argument(
        "--precompile-dispatch", action=argparse.BooleanOptionalAction, default=True,
        help="prepare TD dispatch, graph storage and Sessions before inference (default: enabled); no model execution",
    )
    parser.add_argument(
        "--mtp-steps",
        type=int,
        default=0,
        help="draft steps after each target forward; 0 disables MTP and 1 uses hidden-only MTP",
    )
    parser.add_argument("--mtp-fused-extend", action=argparse.BooleanOptionalAction, default=None,
                        help="run BS1 fused extend with a rolling target window (default for 2 or more MTP steps)")
    parser.add_argument("--rope-tables", type=Path, help="BF16 .pt dictionary: sin, cos, index_rope")
    parser.add_argument("--op-backends", default=None,
                        help="use runtime adapter routes by default; ascendc, td, or a JSON routing map overrides them; Golden is unchanged")
    parser.add_argument(
        "--execution-backend",
        choices=("aicpu", "decentralized"),
        default=os.environ.get("BLADE_EXECUTION_BACKEND", "aicpu"),
        help="TD execution backend (default: BLADE_EXECUTION_BACKEND or aicpu)",
    )
    parser.add_argument(
        "--td",
        action="append",
        default=[],
        metavar="OP",
        help="run the named operator through TD; repeat or use comma-separated names",
    )
    parser.add_argument("--hardware", default="950")
    parser.add_argument("--scope", choices=("final", "boundaries"), default="final")
    parser.add_argument(
        "--atol", type=float, default=0.0,
        help="absolute comparison tolerance (default: 0 for strict diagnostics)",
    )
    parser.add_argument(
        "--rtol", type=float, default=0.0,
        help="relative comparison tolerance (default: 0 for strict diagnostics)",
    )
    parser.add_argument("--timeout", "--deadline-seconds", dest="timeout", type=float, default=7200)
    parser.add_argument("--heartbeat-seconds", type=float, default=10)
    parser.add_argument(
        "--launch-timeout",
        type=float,
        default=1200,
        help="TD replay watchdog in seconds (default: %(default)s). Set to 0 to disable it.",
    )
    parser.add_argument("--force-golden", action="store_true")
    parser.add_argument(
        "--hash-checkpoint", action="store_true", help="hash shard contents instead of size/mtime metadata"
    )
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument(
        "--performance", action=argparse.BooleanOptionalAction, default=True,
        help="collect and print performance metrics (default: enabled; use --no-performance to disable)",
    )
    parser.add_argument("--verbose", action="store_true", help="stream full worker and comparison logs")
    parser.add_argument(
        "--memory-sample-seconds", type=float, default=DEFAULT_MEMORY_SAMPLE_SECONDS,
        help="target sampling interval in seconds for additional Golden/TD peak-memory workers "
             "(default: %(default)s, which skips those workers)",
    )
    parser.add_argument("--worker", choices=("blockrt", "td"), help=argparse.SUPPRESS)
    parser.add_argument("--case-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--result-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--reference-case", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--mtp-model-path", type=Path, help=argparse.SUPPRESS)
    return parser


def _uses_fused_mtp(args):
    requested = getattr(args, "mtp_fused_extend", None)
    return args.mtp_steps > 1 if requested is None else requested


def _physical_world_size(*, tp_size, ep_size=1, disable_comm=False):
    """Number of physical worker processes/devices for one model layout."""
    if disable_comm:
        return 1
    return int(ep_size) if int(ep_size) > 1 else int(tp_size)


def _resolve_op_backends(value):
    if value is None:
        return None
    if value and value.lower() in ("td", "ascendc", "auto"):
        return {"*": value.lower()}
    backends = json.loads(value) if value else {}
    if not isinstance(backends, dict) or any(v not in ("auto", "td", "ascendc") for v in backends.values()):
        raise ValueError("--op-backends must be ascendc, td, auto, or a JSON operator routing map")
    return backends


def _validate(args, checkpoint):
    if args.tp_size not in (1, 2, 4, 8):
        raise ValueError(
            "GLM5.2 TP must be 1, 2, 4 or 8; head/weight dimensions cannot support arbitrary 3/5/6/7 ranks"
        )
    logical_tp = args.tp_size
    ep_size = int(getattr(args, "ep_size", 1))
    if ep_size < 1 or ep_size > 8:
        raise ValueError("GLM5.2 EP must be in 1..8")
    if ep_size > 1:
        if args.tp_size != 1:
            raise ValueError("EP expert parallelism requires logical TP=1")
        if args.disable_comm:
            raise ValueError("--disable-comm is incompatible with EP")
        if int(checkpoint["n_routed_experts"]) % ep_size:
            raise ValueError("checkpoint routed experts cannot divide EP size")
    logical_fixture = args.disable_comm and int(checkpoint["num_hidden_layers"]) == 10
    layers = (
        78 if logical_fixture and args.full_model
        else int(checkpoint["num_hidden_layers"]) if args.full_model else args.layers
    )
    if not 1 <= layers or (layers > int(checkpoint["num_hidden_layers"]) and not logical_fixture):
        raise ValueError("--layers must be within checkpoint layer count")
    for name in ("num_attention_heads", "intermediate_size", "moe_intermediate_size", "vocab_size"):
        if int(checkpoint[name]) % logical_tp:
            raise ValueError(f"checkpoint {name} cannot divide logical TP={logical_tp}")
    physical_tp = _physical_world_size(
        tp_size=args.tp_size, ep_size=ep_size, disable_comm=args.disable_comm)
    if args.device_id < 0 or args.device_id + physical_tp > 8:
        raise ValueError("consecutive local devices must fit within device 0..7")
    if args.tokens < 1 or min(args.decode_steps, args.mtp_steps) < 0:
        raise ValueError("tokens must be positive; decode/MTP steps must be nonnegative")
    decode_width = args.mtp_steps + 1 if args.verify_shaped_decode and args.mtp_steps else 1
    schedule = None
    if args.output_tokens:
        schedule = ServingKVSchedule(args.kv_prefix_tokens or args.tokens, args.output_tokens, args.mtp_steps,
                                     args.accept_length, args.capacity)
        if args.kv_prefix_tokens and args.kv_prefix_tokens < args.tokens:
            raise ValueError("--kv-prefix-tokens must cover the real prefill")
        if not args.verify_shaped_decode or not _uses_fused_mtp(args):
            raise ValueError("serving diagnostics require verify-shaped fused MTP")
        if args.decode_steps not in (0, schedule.rounds):
            raise ValueError("--decode-steps must equal ceil(output-tokens / accept-length), or be omitted")
        args.decode_steps = schedule.rounds
    if not schedule and args.capacity < args.tokens + args.decode_steps * decode_width + args.mtp_steps:
        raise ValueError("--capacity is too small for prefill and appended decode/MTP tokens")
    if args.mtp_steps and int(checkpoint.get("num_nextn_predict_layers", 0)) < 1:
        raise ValueError("checkpoint has no MTP layers")
    if _uses_fused_mtp(args) and (
            args.mtp_steps < 2 or args.tokens <= args.mtp_steps + 1
            or int(checkpoint.get("num_nextn_predict_layers", 0)) != 1
            or (schedule.maximum_position if schedule else
                args.tokens + args.decode_steps * decode_width + args.mtp_steps - 1) >= FUSED_MTP_PAGE_COUNT * 128):
        raise ValueError("fused extend needs one NextN layer, N>1, a nonempty prefix and 128 KV pages")
    if not all(math.isfinite(v) and v >= 0 for v in (args.atol, args.rtol)):
        raise ValueError("tolerances must be finite and nonnegative")
    if not all(math.isfinite(v) and v > 0 for v in (args.timeout, args.heartbeat_seconds)):
        raise ValueError("timeout and heartbeat interval must be finite and positive")
    if not math.isfinite(args.launch_timeout) or args.launch_timeout < 0:
        raise ValueError("--launch-timeout must be finite and nonnegative")
    if not math.isfinite(args.memory_sample_seconds) or args.memory_sample_seconds < 0:
        raise ValueError("--memory-sample-seconds must be finite and nonnegative")
    ids = json.loads(args.input_ids) if args.input_ids else [args.token_id] * args.tokens
    if (
        not isinstance(ids, list)
        or len(ids) != args.tokens
        or any(type(v) is not int or not 0 <= v < int(checkpoint["vocab_size"]) for v in ids)
    ):
        raise ValueError("input IDs must be a --tokens-long JSON list inside checkpoint vocabulary")
    backends = _resolve_op_backends(args.op_backends) or {}
    for item in args.td:
        for op in (part.strip() for part in item.split(",")):
            if not op:
                raise ValueError("--td operator names must not be empty")
            if op in backends and backends[op] != "td" and args.op_backends != "ascendc":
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
        # tp_size is the model's logical tensor parallel degree. Physical
        # process count is separate so --disable-comm can run logical TP8 on
        # one device without invalidating the model/cache identity.
        "tp_size": args.tp_size,
        "ep_size": int(getattr(args, "ep_size", 1)),
        "physical_tp_size": _physical_world_size(
            tp_size=args.tp_size, ep_size=getattr(args, "ep_size", 1),
            disable_comm=args.disable_comm),
        "tokens": ids,
        "capacity": args.capacity,
        "decode_steps": args.decode_steps,
        "mtp_steps": args.mtp_steps,
        "output_tokens": args.output_tokens,
        "accept_length": args.accept_length,
        "kv_prefix_tokens": args.kv_prefix_tokens,
        "verify_shaped_decode": bool(args.verify_shaped_decode),
        **({"mtp_fused_extend": True} if _uses_fused_mtp(args) else {}),
        "disable_communication": bool(args.disable_comm),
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
        "kv_workload_source": _hash(TESTS / "glm52_kv_workload.py"),
        "golden_compat_source": _hash(TESTS / "glm52_golden_compat.py") if args.output_tokens else None,
        "local_fixture_source": _hash(TESTS / "glm52_local_fixture.py") if args.disable_comm else None,
        "op_backends": json.loads(args.op_backends) if args.op_backends else {},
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


def _mtp_names(step):
    prefix = "" if step == 0 else f"decode_{step - 1}."
    phase = "mtp_prefill" if step == 0 else "mtp_decode"
    request = "mtp_request.pt" if step == 0 else f"decode_{step - 1}_mtp_request.pt"
    return prefix, phase, request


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
        if state["conditions"].get("mtp_fused_extend"):
            retain_storage = state["conditions"]["scope"] == "boundaries"
            if retain_storage:
                required.update(f"mtp_prefill.mtp_attention.step_0.{name}"
                                for name in MTP_ATTENTION_BOUNDARIES)
            for step in range(state["conditions"]["decode_steps"] + 1):
                prefix = _mtp_names(step)[0]
                required.update(prefix + name for name in FUSED_MTP_OUTPUTS)
                if retain_storage:
                    for draft_step in range(state["conditions"]["mtp_steps"]):
                        required.add(f"{prefix}mtp_logits_{draft_step}")
                        required.update(
                            f"{prefix}mtp_attention.step_{draft_step}.{name}"
                            for name in MTP_ATTENTION_BOUNDARIES
                        )
        elif state["conditions"]["mtp_steps"]:
            for step in range(state["conditions"]["decode_steps"] + 1):
                prefix, phase, _ = _mtp_names(step)
                required.update((prefix + phase + "_hidden", prefix + "mtp_final_hidden",
                                 prefix + "mtp_final_positions"))
                if state["conditions"]["mtp_steps"] > 1:
                    required.add(prefix + "mtp_tokens")
        for rank in range(size):
            root = directory / f"rank_{rank}"
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            if manifest["key"] != key or manifest["rank"] != rank:
                return False
            if _hash(root / "lifecycle.json") != manifest["lifecycle"]:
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
                request_names.update(_mtp_names(step)[2]
                                     for step in range(state["conditions"]["decode_steps"] + 1))
            if state["conditions"].get("output_tokens") and state["conditions"].get("kv_prefix_tokens"):
                request_names.add("kv-seed.pt")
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


def _npu_process_memory(text, pids):
    """Parse npu-smi's process table, using host or container PIDs as printed."""
    columns, device, devices = None, None, {}
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [re.sub(r"\s+", " ", cell.strip()) for cell in line.split("|")[1:-1]]
        lower = [cell.lower() for cell in cells]
        if "process id" in lower and "process memory(mb)" in lower:
            di = next((i for i, cell in enumerate(lower) if cell.startswith("npu")), None)
            if di is None:
                raise ValueError("npu-smi process table has no device column")
            # Prefer namespace-local PIDs where the tool supplies them. Zero
            # denotes no container; then the ordinary process ID is used.
            pi = ([lower.index("process id in container")]
                  if "process id in container" in lower else []) + [lower.index("process id")]
            columns = di, pi, lower.index("process memory(mb)")
            device = None
            continue
        if columns is None or len(cells) <= max(columns[0], columns[2], *columns[1]):
            continue
        di, pi, mi = columns
        if re.fullmatch(r"\d+(?: \d+)*", cells[di]):
            device = cells[di].replace(" ", ":")
        process = next((int(cells[i]) for i in pi if cells[i].isdigit() and int(cells[i]) > 0), None)
        if process not in pids:
            continue
        if device is None or not re.fullmatch(r"\d+(?:\.\d+)?", cells[mi]):
            raise ValueError("npu-smi returned an invalid worker memory row")
        used = int(float(cells[mi]) * 2**20)
        processes = devices.setdefault(device, {})
        pid = str(process)
        processes[pid] = max(processes.get(pid, 0), used)
    if columns is None:
        raise ValueError("npu-smi process memory table is unavailable or unsupported")
    return devices


def _npu_proc_memory(text, device, pids):
    """Parse the faster per-card query; unlike the full table it has no PID aliases."""
    header = re.search(r"NPU ID\s*:\s*(\d+)\s*$", text, re.MULTILINE)
    if header is None or header[1] != device:
        raise ValueError("npu-smi proc-mem returned an unsupported device header")
    processes = {}
    for line in text.splitlines():
        if "Process id:" not in line:
            continue
        row = re.search(r"Process id:\s*(\d+).*Process memory\(MB\):\s*(\d+(?:\.\d+)?)\s*$", line)
        if row is None:
            raise ValueError("npu-smi proc-mem returned an invalid process row")
        if int(row[1]) in pids:
            processes[row[1]] = max(processes.get(row[1], 0), int(float(row[2]) * 2**20))
    return {device: processes} if processes else {}


class _ExternalMemory:
    """Sample management counters outside workers; never initialize an NPU context."""

    def __init__(self, path, interval, expected_devices):
        self.path, self.interval, self.expected_devices = path, interval, expected_devices
        self.stop = threading.Event()
        self.thread = None
        self.report = dict(version=2, source="npu-smi process memory(MB)",
                           interval_s=interval, expected_devices=expected_devices,
                           available=False, errors=[], peak_bytes_by_device={},
                           sample_count=0, query_count=0, query_methods=[],
                           max_query_s=None, mean_query_s=None,
                           max_sample_gap_s=None, mean_sample_gap_s=None,
                           peak_is_lower_bound=True)

    def __enter__(self):
        return self

    def start(self, pid):
        if self.path is None:
            return
        executable = shutil.which("npu-smi")
        if not self.interval or not sys.platform.startswith("linux") or not executable:
            self.report["reason"] = "sampling disabled, /proc unavailable, or npu-smi not found"
            return
        def sample():
            query_total, gap_total, last_sample = 0.0, 0.0, None
            fast_devices, fast_disabled = (), False

            def query(arguments):
                result = subprocess.run([executable, "info", *arguments], capture_output=True,
                                        text=True, errors="replace", timeout=5, check=True,
                                        env={**os.environ, "LC_ALL": "C", "LANG": "C"})
                return result.stdout

            # A round never overlaps the next one. Per-card queries within one
            # round run in parallel so eight cards do not multiply its latency.
            with ThreadPoolExecutor(max_workers=min(8, max(1, self.expected_devices))) as pool:
                while not self.stop.is_set():
                    before = time.monotonic()
                    try:
                        pids = set(_process_descendants(pid)) | {pid}
                        if fast_devices and not fast_disabled:
                            futures = {device: pool.submit(query, ["-t", "proc-mem", "-i", device])
                                       for device in fast_devices}
                            outputs, failures = {}, []
                            for device, future in futures.items():
                                try:
                                    outputs[device] = future.result()
                                except (OSError, subprocess.SubprocessError) as error:
                                    failures.append(error)
                            pids.update(_process_descendants(pid))
                            devices = {}
                            try:
                                if failures:
                                    raise failures[0]
                                for device, output in outputs.items():
                                    devices.update(_npu_proc_memory(output, device, pids))
                                if set(devices) != set(fast_devices):
                                    raise ValueError("proc-mem could not match all worker PIDs (workers exited or PID namespaces differ)")
                                method = "proc-mem parallel"
                            except (OSError, ValueError, subprocess.SubprocessError) as error:
                                fast_disabled = True
                                self.report["fast_query_fallback"] = str(error)
                        if not fast_devices or fast_disabled:
                            output = query([])
                            pids.update(_process_descendants(pid))
                            devices = _npu_process_memory(output, pids)
                            method = "info process table"
                            # Discover actual management IDs from our workers,
                            # never assume Torch's logical IDs are npu-smi IDs.
                            if (not fast_disabled and len(devices) == self.expected_devices
                                    and all(device.isdigit() for device in devices)):
                                fast_devices = tuple(sorted(devices))
                        finished = time.monotonic()
                        duration = finished - before
                        self.report["query_count"] += 1
                        query_total += duration
                        self.report["max_query_s"] = max(self.report["max_query_s"] or 0, duration)
                        self.report["mean_query_s"] = query_total / self.report["query_count"]
                        if method not in self.report["query_methods"]:
                            self.report["query_methods"].append(method)
                        if devices:
                            self.report["sample_count"] += 1
                            if last_sample is not None:
                                gap = finished - last_sample
                                gap_total += gap
                                self.report["max_sample_gap_s"] = max(self.report["max_sample_gap_s"] or 0, gap)
                                self.report["mean_sample_gap_s"] = gap_total / (self.report["sample_count"] - 1)
                            last_sample = finished
                            if len(devices) == self.expected_devices:
                                self.report["complete_device_sample_count"] = self.report.get("complete_device_sample_count", 0) + 1
                        for device, processes in devices.items():
                            peaks = self.report["peak_bytes_by_device"]
                            peaks[device] = max(peaks.get(device, 0), sum(processes.values()))
                    except (OSError, ValueError, subprocess.SubprocessError) as error:
                        # Preserve observed peaks, but do not compare a truncated
                        # management measurement as if coverage were complete.
                        self.report["errors"].append(str(error))
                        break
                    self.stop.wait(max(0, self.interval - (time.monotonic() - before)))

        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()

    def __exit__(self, *exc):
        self.stop.set()
        if self.thread is not None:
            self.thread.join()
        if self.path is None:
            return
        peaks = self.report["peak_bytes_by_device"]
        self.report["observed_devices"] = len(peaks)
        self.report["available"] = (not self.report["errors"] and len(peaks) == self.expected_devices
                                    and self.report.get("complete_device_sample_count", 0) > 0)
        self.report["peak_bytes_per_device_max"] = max(peaks.values()) if peaks else None
        if not self.report["available"]:
            self.report.setdefault("reason", "did not observe all worker devices, or management query failed")
        try:
            _json(self.path, self.report)
        except OSError as error:
            print(f"[MEMORY_SAMPLE_SAVE_FAILED] {error}", file=sys.stderr, flush=True)


_REPLAY_EVENT_RANKED_RE = re.compile(
    r"\[rank(\d+)\]\s*\[(TD_REPLAY_BEGIN|TD_REPLAY_END)(?:\s+seq=(\d+))?\]"
)
_REPLAY_EVENT_UNRANKED_RE = re.compile(
    r"^\s*\[(TD_REPLAY_BEGIN|TD_REPLAY_END)(?:\s+seq=(\d+))?\]\s*$"
)
_REPLAY_RANK_PREFIX_RE = re.compile(r"\[rank\d+\]")
_REPLAY_SEQ_LOCK = threading.Lock()
_REPLAY_SEQ = {}


def _emit_replay_marker(rank, kind, seq):
    """Emit a complete framed watchdog marker in one atomic POSIX write when possible."""
    record = f"[rank{rank}] [TD_REPLAY_{kind} seq={seq}]\n"
    try:
        sys.stdout.flush()
        os.write(sys.stdout.fileno(), record.encode("utf-8"))
    except (AttributeError, OSError, io.UnsupportedOperation):
        sys.stdout.write(record)
        sys.stdout.flush()


def _parse_replay_events(line, *, allow_unranked=True):
    """Parse framed replay watchdog markers from one log line.

    Returns a list of ``(rank_key, event_name, seq_or_none)`` tuples.
    Concatenated multi-rank records on one line keep each rank paired with its
    own marker. Diagnostic prose with an intervening prefix is ignored.
    """
    if _REPLAY_RANK_PREFIX_RE.search(line):
        return [
            (m.group(1), m.group(2), int(m.group(3)) if m.group(3) is not None else None)
            for m in _REPLAY_EVENT_RANKED_RE.finditer(line)
        ]
    if allow_unranked:
        match = _REPLAY_EVENT_UNRANKED_RE.match(line)
        if match is not None:
            return [
                (
                    "worker",
                    match.group(1),
                    int(match.group(2)) if match.group(2) is not None else None,
                )
            ]
    return []


def _run_logged(command, cwd, env, log, timeout, interval, *, launch_timeout=0, verbose=False,
                memory_output=None, memory_interval=DEFAULT_MEMORY_SAMPLE_SECONDS, memory_devices=1):
    log.parent.mkdir(parents=True, exist_ok=True)
    if verbose:
        print(f"[COMMAND] {json.dumps(command)}", flush=True)
    print(f"[LOG] {log}", flush=True)
    with log.open("w", encoding="utf-8") as output, _ExternalMemory(
        memory_output, memory_interval, memory_devices
    ) as memory:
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
        overdue_violations = []
        protocol_errors = []
        launch_lock = threading.Lock()
        state_cv = threading.Condition(launch_lock)
        child_rc = None
        reader_error = None
        allow_unranked = int(memory_devices) <= 1

        def wait_child():
            nonlocal child_rc
            rc = child.wait()
            with state_cv:
                child_rc = rc
                state_cv.notify_all()

        def relay():
            nonlocal reader_error
            try:
                for line in child.stdout:
                    if launch_timeout:
                        events = _parse_replay_events(line, allow_unranked=allow_unranked)
                        if events:
                            now = time.monotonic()
                            with state_cv:
                                for key, event_name, seq in events:
                                    if event_name == "TD_REPLAY_BEGIN":
                                        queue = pending_launches.setdefault(key, deque())
                                        if seq is not None and any(s == seq for _, s in queue):
                                            protocol_errors.append(f"duplicate BEGIN rank={key} seq={seq}")
                                        else:
                                            queue.append((now, seq))
                                    else:
                                        queue = pending_launches.get(key)
                                        matched = None
                                        if queue:
                                            if seq is not None:
                                                for idx, item in enumerate(queue):
                                                    if item[1] == seq:
                                                        matched = item
                                                        del queue[idx]
                                                        break
                                            else:
                                                matched = queue.popleft()
                                            if not queue:
                                                del pending_launches[key]
                                        if matched is None:
                                            protocol_errors.append(f"unmatched END rank={key} seq={seq}")
                                        else:
                                            elapsed_launch = now - matched[0]
                                            if elapsed_launch >= launch_timeout:
                                                overdue_violations.append(
                                                    (key, matched[1], round(elapsed_launch, 6))
                                                )
                                state_cv.notify_all()
                    output.write(line)
                    output.flush()
                    if verbose:
                        sys.stdout.write(line)
                        sys.stdout.flush()
            except BaseException as exc:
                with state_cv:
                    reader_error = exc
                    state_cv.notify_all()

        reader = threading.Thread(target=relay, daemon=True)
        waiter = threading.Thread(target=wait_child, daemon=True)
        reader.start()
        waiter.start()
        start = time.monotonic()
        next_heartbeat = start + interval
        finished = False
        descendants = {}
        try:
            memory.start(child.pid)
            while True:
                descendants.update(_process_descendants(child.pid))
                with state_cv:
                    now = time.monotonic()
                    if reader_error is not None:
                        raise reader_error
                    if overdue_violations:
                        raise TimeoutError(
                            f"TD replay exceeded {launch_timeout}s; overdue={overdue_violations}; see {log}"
                        )
                    if launch_timeout and pending_launches:
                        overdue = {
                            rank: len(starts)
                            for rank, starts in pending_launches.items()
                            if now - starts[0][0] >= launch_timeout
                        }
                        if overdue:
                            raise TimeoutError(
                                f"TD replay exceeded {launch_timeout}s; pending={overdue}; see {log}"
                            )
                    if child_rc is not None:
                        result = child_rc
                        break
                    elapsed = now - start
                    if elapsed >= timeout:
                        raise TimeoutError(f"deadline exceeded; see {log}")
                    if now >= next_heartbeat:
                        # Heartbeats are liveness diagnostics, not performance
                        # output, so keep them visible even without --verbose.
                        print(
                            f"[HEARTBEAT] {log.stem} elapsed_s={elapsed:.1f} liveness_only=true",
                            flush=True,
                        )
                        next_heartbeat = now + interval
                    wait = min(
                        max(0.005, next_heartbeat - now),
                        max(0.005, timeout - elapsed),
                    )
                    if launch_timeout and pending_launches:
                        remaining = (
                            min(starts[0][0] for starts in pending_launches.values())
                            + launch_timeout
                            - now
                        )
                        wait = min(wait, max(0.001, remaining))
                    state_cv.wait(timeout=wait)
            reader.join(timeout=10)
            waiter.join(timeout=5)
            if reader.is_alive():
                raise RuntimeError(f"child exited with descendants holding its output pipe; see {log}")
            if reader_error is not None:
                raise reader_error
            if overdue_violations:
                raise TimeoutError(
                    f"TD replay exceeded {launch_timeout}s; overdue={overdue_violations}; see {log}"
                )
            if launch_timeout and result == 0:
                if pending_launches:
                    unclosed = {rank: len(starts) for rank, starts in pending_launches.items()}
                    raise RuntimeError(
                        f"TD worker exited with unclosed replay markers; pending={unclosed}; see {log}"
                    )
                if protocol_errors:
                    raise RuntimeError(
                        f"TD replay watchdog protocol error: {protocol_errors}; see {log}"
                    )
            finished = result == 0
            return result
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
                waiter.join(timeout=5)
                if reader.is_alive():
                    try:
                        os.killpg(child.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    reader.join(timeout=10)

            if not reader.is_alive():
                child.stdout.close()


def _port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _worker_command(args, kind, case, result, reference=None):
    command = [sys.executable, "-u", "-B"]
    physical_tp = _physical_world_size(
        tp_size=args.tp_size, ep_size=getattr(args, "ep_size", 1),
        disable_comm=args.disable_comm)
    if physical_tp > 1:
        command += [
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            f"--nproc-per-node={physical_tp}",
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
    if args.disable_comm:
        command.append("--disable-comm")
    if reference:
        command += ["--reference-case", str(reference)]
    if args.op_backends:
        command += ["--op-backends", args.op_backends]
    for item in args.td:
        command += ["--td", item]
    if args.mtp_model_path is not None:
        command += ["--mtp-model-path", str(args.mtp_model_path)]
    if _uses_fused_mtp(args):
        command += ["--mtp-fused-extend"]
    if args.verify_shaped_decode:
        command += ["--verify-shaped-decode"]
    if kind == "td":
        command += ["--precompile-dispatch" if args.precompile_dispatch
                    else "--no-precompile-dispatch"]
        command += ["--execution-backend", args.execution_backend]
    if not args.performance:
        command += ["--no-performance"]
    return command


def _worker_environment(args, kind, result):
    runtime_home = Path(args.runtime_home).resolve()
    env = os.environ.copy()
    # Directory selection is explicit; compiler/library paths and the prepared
    # Conda environment are inherited without filtering or runtime switching.
    if kind == "blockrt":
        artifact_home = _runtime_artifact_home(runtime_home)
        env.update(
            MEGA_RUNTIME_HOME=str(runtime_home),
            MEGA_KERNEL_HOME=str(artifact_home),
            MEGA_KERNEL_DIR=str(runtime_home),
        )
        runtime_ld = f"{artifact_home}{os.pathsep}{artifact_home / 'lib'}"
        prev_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = runtime_ld + (os.pathsep + prev_ld if prev_ld else "")
        if _uses_fused_mtp(args):
            env.update(MK_FUSED_DRAFT="1", MK_FUSED_DRAFT_STEP_OPT="1")
    elif args.execution_backend != "decentralized":
        td_home = env.get("MEGA_KERNEL_HOME", "").strip()
        if not td_home:
            raise RuntimeError("TD worker requires MEGA_KERNEL_HOME from its prepared TD environment")
        td_ld = f"{td_home}{os.pathsep}{Path(td_home) / 'lib'}"
        prev_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = td_ld + (os.pathsep + prev_ld if prev_ld else "")
    if kind == "td":
        env["GLM52_TRACE_REPLAY"] = "0"  # Pipeline watchdog markers surround the timer.
        env.setdefault("MK_STAGE_TIMING", "1")
    inherited = env.get("PYTHONPATH", "")
    if kind == "blockrt":
        runtime_python = str(runtime_home / "python")
        env["PYTHONPATH"] = runtime_python + (os.pathsep + inherited if inherited else "")
    else:
        env["PYTHONPATH"] = inherited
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
        verbose=args.verbose,
        memory_output=(result / "external_memory.json"
                       if args.performance and args.memory_sample_seconds > 0 else None),
        memory_interval=args.memory_sample_seconds,
        memory_devices=_physical_world_size(
            tp_size=args.tp_size, ep_size=getattr(args, "ep_size", 1),
            disable_comm=args.disable_comm),
    )
    if status:
        first = next(iter(_failure_details(result / f"{kind}.log")), "no error detail")
        raise RuntimeError(f"{kind} worker exit={status}: {first}; see {result / (kind + '.log')}")


def _model_args(kind, checkpoint, count, size, rank, *, ep_size=1, ep_rank=0):
    if kind == "blockrt":
        from blockrt.models.glm_5_2.model_args import ModelArgsGLM5
    else:
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.model_args import ModelArgsGLM5
    args = ModelArgsGLM5()
    for key, value in checkpoint.items():
        if hasattr(args, key) and key != "mlp_quantization_plan":
            setattr(args, key, value)
    args.num_hidden_layers, args.tp_size, args.tp_rank = count, size, rank
    args.ep_size, args.ep_rank = int(ep_size), int(ep_rank)
    # The reference loader iterates dense layers independently of total layers.
    args.first_k_dense_replace = min(args.first_k_dense_replace, count)
    return args


def _mtp_model_args(kind, checkpoint, conditions, size, rank, *,
                    ep_size=1, ep_rank=0):
    # Preserve the original NextN offset for reduced target tests, but keep
    # NextN outside the target prefix when a local fixture expands its layers.
    start = max(conditions["checkpoint_layers"], conditions["layers"])
    return _model_args(kind, checkpoint, start, size, rank,
                       ep_size=ep_size, ep_rank=ep_rank)


def _model_dict(args):
    # Reference ModelArgsGLM5 is a regular class with annotated defaults;
    # TD uses a dataclass. Both must expose the same cache construction fields.
    if is_dataclass(args):
        return asdict(args)
    names = set(getattr(type(args), "__annotations__", {})) | set(vars(args))
    return {name: getattr(args, name) for name in names if not name.startswith("_")}


def _step_info(template, rope, positions, device, *, table_width=None):
    import torch

    length = int(positions.max()) + 1
    positions = positions.to(device=device, dtype=torch.int64).reshape(-1)
    count = positions.numel()
    blocks = (length + 127) // 128 if table_width is None else table_width
    pool_offset = 128 if not template.v_cache else 0
    pages = torch.arange(blocks, dtype=torch.int32, device=device)
    # Fresh BS1 SGLang allocator reserves physical page zero. Valid pages
    # start at one; unused table entries retain the handoff's dense fill.
    if pool_offset:
        pages = pages + (pages * 128 < length).to(torch.int32)
    return replace(
        template,
        num_tokens=count,
        num_blocks=blocks,
        block_tables=pages.reshape(1, blocks),
        q_seq_len=torch.tensor([count], dtype=torch.int32, device=device),
        kv_seq_len=torch.tensor([length], dtype=torch.int32, device=device),
        slot_mapping=(positions + pool_offset).reshape(-1, 1),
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


def _mtp_graph(kind, runner, hidden, *, fused=False):
    """Locate the graph that returned these outputs, including cache hits."""
    if kind == "td":
        return runner.last_prepared_image
    native = runner._fused_extend_graph_runner if fused else runner._mtp_graph_runner
    for key, output in native._outputs.items():
        if (key in native.graph_cache._cache
                and output.final_hidden_states.data_ptr() == hidden.data_ptr()):
            return native.graph_cache._cache[key]
    raise RuntimeError("MTP output has no matching live Golden graph")


def _td_output_map(graph):
    """Return logical-shape-restored output tensors from a target runtime or output mapping."""
    if isinstance(graph, dict):
        return graph
    if hasattr(graph, "last_outputs"):
        return graph.last_outputs
    if hasattr(graph, "output_owners"):
        return graph.output_owners
    raise RuntimeError("TD target object missing logical output map for boundary capture")


def _normalization_boundaries(kind, graph):
    """Read each captured norm's live inputs/outputs without adding DAG nodes."""
    if kind == "td":
        return {k: v for k, v in _td_output_map(graph).items() if k.startswith("normalization.")}
    if kind == "blockrt":
        nodes = ((node.op_name, node.inputs, node.outputs) for node in graph._nodes)
        resolve = lambda value: value
    else:
        raise ValueError(f"unsupported Golden kind {kind!r}")
    result, index = {}, 0
    for name, inputs, outputs in nodes:
        if not name.endswith("rms_norm"):
            continue
        for role, values in (("input", inputs), ("output", outputs)):
            for slot, value in enumerate(values):
                result[f"normalization.{index}.{role}_{slot}"] = resolve(value)
        index += 1
    return result


def _indexer_boundaries(kind, graph):
    """Persist actual Indexer operands, including paged cache bindings."""
    if kind == "td":
        return {k: v for k, v in _td_output_map(graph).items() if k.startswith("indexer.")}
    if kind == "blockrt":
        nodes = ((node.op_name, node.inputs, node.outputs) for node in graph._nodes)
        resolve = lambda value: value
    else:
        raise ValueError(f"unsupported Golden kind {kind!r}")
    result, index = {}, 0
    names = ("query", "key", "weights", "query_scale", "key_scale", "query_lengths", "kv_lengths", "page_table")
    for name, inputs, _ in nodes:
        if name.endswith("quant_lightning_indexer"):
            result.update({f"indexer.{index}.{label}": resolve(value)
                           for label, value in zip(names, inputs, strict=True)})
            index += 1
    return result


def _mtp_attention_boundaries(kind, graph):
    """Inspect every recurrent attention use, including its exact metadata.

    Layer diagnostics point to the last invocation of a reused MTP layer.
    Dump captures keep all intermediates alive, so read each captured node
    to expose the earlier steps without adding computations to either graph.
    """
    if kind == "td":
        owners = _td_output_map(graph)
        result = {}
        step = 0
        while True:
            prefix = f"mtp_attention.step_{step}."
            if not all((prefix + label) in owners for label in MTP_ATTENTION_BOUNDARIES):
                break
            q = owners[prefix + "query"]
            idx = owners[prefix + "indices"]
            lat = owners[prefix + "latent"]
            result[prefix + "query"] = q.reshape(-1, *q.shape[-2:])
            result[prefix + "indices"] = idx.reshape(-1, idx.shape[-1])
            result[prefix + "block_table"] = owners[prefix + "block_table"]
            result[prefix + "query_lengths"] = owners[prefix + "query_lengths"]
            result[prefix + "kv_lengths"] = owners[prefix + "kv_lengths"]
            result[prefix + "latent"] = lat.reshape(-1, *lat.shape[-2:])
            step += 1
        return result
    if kind == "blockrt":
        nodes = ((node.op_name, node.inputs, node.outputs)
                 for node in graph._nodes)
        resolve = lambda value: value
    else:
        raise ValueError(f"unsupported Golden kind {kind!r}")
    result = {}
    step = 0
    for name, inputs, outputs in nodes:
        if not name.endswith("kv_quant_sparse_flash_attention"):
            continue
        query, indices, table, query_lengths, kv_lengths = (
            resolve(inputs[i]) for i in (0, 3, 4, 5, 6)
        )
        latent = resolve(outputs[0])
        values = (query.reshape(-1, *query.shape[-2:]),
                  indices.reshape(-1, indices.shape[-1]), table, query_lengths,
                  kv_lengths, latent.reshape(-1, *latent.shape[-2:]))
        prefix = f"mtp_attention.step_{step}."
        result.update({prefix + label: value for label, value in
                       zip(MTP_ATTENTION_BOUNDARIES, values, strict=True)})
        step += 1
    return result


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
                if name not in runner.last_outputs:
                    raise KeyError(f"TD MTP boundary capture missing required boundary {name!r}")
                result[name] = runner.last_outputs[name]
    return result


def _batch_key(ids, info):
    import torch

    batch = getattr(info, "batch_size", None)
    if batch is None:
        lengths = getattr(info, "q_seq_len", None)
        if isinstance(lengths, torch.Tensor):
            batch = lengths.numel()
    batch = 1 if batch is None else int(batch)
    count = int(ids.shape[0])
    return (batch, count // batch if batch else 0, int(info.num_blocks or 0),
            int(info.mask_type or 0), count)


class _ReplayInputs:
    """Shared caller-side staging used by Golden and TD measurements."""

    _CACHE_BINDING_FIELDS = frozenset((
        "k_cache", "v_cache", "index_k_buffer", "index_k_scale_buffer",
    ))

    def __init__(self):
        self.buffers = {}
        self.layouts = {}

    def prepare(self, ids, positions, info, *, invalidate):
        return self._prepare(_batch_key(ids, info), (ids, positions, info), invalidate)

    def prepare_mtp(self, ids, positions, hidden, infos, steps, *, invalidate):
        key = ("mtp", ids.numel(), steps, len(infos) - 1)
        return self._prepare(key, (ids, positions, hidden, tuple(infos)), invalidate)

    def prepare_fused_mtp(self, ids, positions, hidden, selection, infos, *, invalidate):
        key = (FUSED_MTP_PHASE, ids.numel())
        return self._prepare(key, (ids, positions, hidden, selection, infos), invalidate)

    def _prepare(self, key, inputs, invalidate):
        layout = self._layout(inputs)
        if key in self.buffers and self.layouts[key] != layout:
            # The graph key can stay the same after a layout or pool change.
            invalidate()
            self.buffers.clear()
            self.layouts.clear()
        if key in self.buffers:
            inputs = self._update(self.buffers[key], inputs)
        self.buffers[key], self.layouts[key] = inputs, layout
        return inputs

    @classmethod
    def _layout(cls, value):
        import torch

        if isinstance(value, torch.Tensor):
            return (tuple(value.shape), str(value.dtype), str(value.device), tuple(value.stride()))
        if is_dataclass(value):
            return tuple(
                (field.name,
                 cls._cache_binding_layout(getattr(value, field.name))
                 if field.name in cls._CACHE_BINDING_FIELDS
                 else cls._layout(getattr(value, field.name)))
                for field in fields(value))
        if isinstance(value, (list, tuple)):
            return tuple(cls._layout(item) for item in value)
        if isinstance(value, dict):
            return tuple((name, cls._layout(item)) for name, item in sorted(value.items()))
        return value

    @classmethod
    def _cache_binding_layout(cls, value):
        """Describe persistent cache identity, including device addresses."""
        import torch

        if isinstance(value, torch.Tensor):
            return ("tensor", int(value.data_ptr()), str(value.device),
                    str(value.dtype), tuple(value.shape), tuple(value.stride()))
        if isinstance(value, (list, tuple)):
            return type(value)(cls._cache_binding_layout(item) for item in value)
        if isinstance(value, dict):
            return tuple((name, cls._cache_binding_layout(item))
                         for name, item in sorted(value.items()))
        return value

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
        if is_dataclass(source):
            if type(target) is not type(source):
                raise ValueError("replay input metadata type changed")
            values = {}
            for field in fields(source):
                old = getattr(target, field.name)
                new = getattr(source, field.name)
                if field.name in cls._CACHE_BINDING_FIELDS:
                    # _prepare already checked the pool bindings.
                    values[field.name] = old
                else:
                    values[field.name] = cls._update(old, new)
            return replace(target, **values)
        return source


class _LaunchHistory:
    """Check graph/Session identity across switches, not just tensor values."""

    def __init__(self, kind, rank, output):
        self.kind, self.rank, self.output = kind, rank, output
        self.events, self.invalidations = [], []
        self.identities, self.boundaries = {}, {}

    def invalidate_mtp(self):
        self.identities = {key: value for key, value in self.identities.items() if key[0] != "mtp"}
        self.boundaries.clear()
        self.invalidations.append({"after_launch": len(self.events), "reason": "MTP input layout changed"})

    def invalidate_target(self):
        self.identities = {key: value for key, value in self.identities.items()
                           if key[0] != "target"}
        self.invalidations.append({"after_launch": len(self.events),
                                   "reason": "target KV binding changed"})

    def _describe(self, graph):
        event = {}
        identity = (id(graph),)
        if self.kind == "td":
            report = graph.runtime_report()
            event.update({name: report[name] for name in (
                "graph_id", "aic_context", "aic_stream", "host_staging",
                "context_uploads", "callback_uploads", "device_graphs",
            )})
            event["compilation"] = graph.compilation_report()
            # Address rebinding can upload the context and callback again.
            # The device can also grow its shared host staging allocation.
            identity += tuple(event[name] for name in (
                "graph_id", "aic_context", "aic_stream",
            ))
        return event, identity

    def prepared(self, key, graph):
        """Remember an unlaunched Session so its first replay must reuse it."""
        event, identity = self._describe(graph)
        self.identities[key] = identity
        return event

    def record(self, step, phase, key, graph):
        event, identity = self._describe(graph)
        event.update(rank=self.rank, step=step, phase=phase, cache_key=key)
        previous = self.identities.get(key)
        if previous is not None and previous != identity:
            raise AssertionError(f"{self.kind} {phase}: cached graph/Session changed for {key}")
        event["cache_reused"] = previous is not None
        self.identities[key] = identity
        self.events.append(event)
        label = "TD_LAUNCH_COMPLETE" if self.kind == "td" else "GOLDEN_LAUNCH_COMPLETE"
        print(f"[{label}] " + json.dumps(event, sort_keys=True), flush=True)

    def finish(self, conditions):
        expected = []
        for step in range(conditions["decode_steps"] + 1):
            expected.append((step, "prefill" if step == 0 else "decode"))
            if conditions.get("mtp_fused_extend"):
                expected.append((step, FUSED_MTP_PHASE))
            elif conditions["mtp_steps"]:
                expected.extend(((step, _mtp_names(step)[1]), (step, "mtp_sequence")))
        if [(event["step"], event["phase"]) for event in self.events] != expected:
            raise AssertionError("target/MTP calls did not follow the interleaved public API order")
        self.save()

    def save(self):
        _json(self.output / "lifecycle.json", dict(
            kind=self.kind, rank=self.rank, launches=self.events, invalidations=self.invalidations))


def _mtp_weight_loader(kind):
    """Return the implementation's public checkpoint loader."""
    if kind == "blockrt":
        from blockrt.models.glm_5_2.weight_loader import load_glm5_2_weights
    else:
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2.weight_loader import load_glm5_2_weights
    return load_glm5_2_weights


def _prepare_mtp_checkpoint(checkpoint, config, destination):
    """Copy only NextN bytes, renumbered for the existing public loaders.

    Both loaders select a prefix of layers. A small standalone checkpoint
    lets them apply their own TP/layout transforms without reading target
    layers again. Payload bytes are copied verbatim, without dtype conversion
    or CPU tensor materialization; all ranks share this read-only fixture.
    """
    start = int(config["num_hidden_layers"])
    count = int(config["num_nextn_predict_layers"])
    index_path = checkpoint / "model.safetensors.index.json"
    if index_path.is_file():
        shards = sorted(set(json.loads(index_path.read_text(encoding="utf-8"))["weight_map"].values()))
    else:
        shards = sorted(path.name for path in checkpoint.glob("*.safetensors"))
    selected = []
    for name in shards:
        path = checkpoint / name
        with path.open("rb") as source:
            header_size = struct.unpack("<Q", source.read(8))[0]
            header = json.loads(source.read(header_size))
        tensors = {}
        for key, metadata in header.items():
            if key.startswith("model.layers."):
                _, _, layer, suffix = key.split(".", 3)
                if start <= int(layer) < start + count:
                    tensors[f"model.layers.{int(layer) - start}.{suffix}"] = metadata
            elif key.startswith("lm_head."):
                tensors[key] = metadata
        if tensors:
            selected.append((path, 8 + header_size, tensors))
    keys = {key for _, _, tensors in selected for key in tensors}
    for layer in range(count):
        if not any(key.startswith(f"model.layers.{layer}.") for key in keys):
            raise ValueError(f"checkpoint has no NextN weights for layer {start + layer}")
    has_shared_head = any(key.startswith("model.layers.0.shared_head.head.") for key in keys)
    destination.mkdir(parents=True, exist_ok=False)
    weight_map, total_size = {}, 0
    for shard_number, (path, data_start, tensors) in enumerate(selected, 1):
        if has_shared_head:
            tensors = {key: value for key, value in tensors.items() if not key.startswith("lm_head.")}
        if not tensors:
            continue
        shard_name = f"model-{shard_number:05d}.safetensors"
        header, offset = {}, 0
        for key, metadata in tensors.items():
            begin, end = metadata["data_offsets"]
            header[key] = {**metadata, "data_offsets": [offset, offset + end - begin]}
            offset += end - begin
            weight_map[key] = shard_name
        encoded = json.dumps(header, separators=(",", ":")).encode()
        encoded += b" " * (-len(encoded) % 8)
        with path.open("rb") as source, (destination / shard_name).open("wb") as output:
            output.write(struct.pack("<Q", len(encoded)))
            output.write(encoded)
            for metadata in tensors.values():
                begin, end = metadata["data_offsets"]
                source.seek(data_start + begin)
                remaining = end - begin
                while remaining:
                    block = source.read(min(8 << 20, remaining))
                    if not block:
                        raise EOFError(f"truncated checkpoint tensor in {path}")
                    output.write(block)
                    remaining -= len(block)
        total_size += offset
    _json(destination / "model.safetensors.index.json",
          {"metadata": {"total_size": total_size}, "weight_map": weight_map})
    _json(destination / "config.json", {**config, "num_hidden_layers": count,
                                       "num_nextn_predict_layers": 0, "first_k_dense_replace": 0})
    print(f"[MTP_WEIGHTS] NextN-only checkpoint: layers={start}:{start + count} "
          f"tensors={len(weight_map)} bytes={total_size}", flush=True)


def _mtp_weights(kind, args, checkpoint, device):
    loader = _mtp_weight_loader(kind)
    common = dict(
        device=device, tp_size=args.tp_size, tp_rank=args.tp_rank,
        ep_size=int(getattr(args, "ep_size", 1)),
        ep_rank=int(getattr(args, "ep_rank", 0)))
    local_args = copy.copy(args)
    local_args.num_hidden_layers = int(args.num_nextn_predict_layers)
    local_args.num_nextn_predict_layers = 0
    # The standalone checkpoint starts at the first NextN routed layer. Its
    # local layer zero must therefore use the expert loader path.
    local_args.first_k_dense_replace = 0
    weights = loader(str(checkpoint), local_args, **common)
    weights = {
        (f"model.layers.{int(args.num_hidden_layers) + int(name.split('.')[2])}."
         + name.split(".", 3)[3] if name.startswith("model.layers.") else name): value
        for name, value in weights.items()
    }
    mtp_head = f"model.layers.{int(args.num_hidden_layers)}.shared_head.head."
    if any(name.startswith(mtp_head) for name in weights):
        # Both names map to the same MTP parameter. Keep the NextN shared head
        # and supply the rank-local slice expected by the public facade.
        weights = {name: value for name, value in weights.items() if not name.startswith("lm_head.")}
        for name, value in tuple(weights.items()):
            if kind != "blockrt" or not name.startswith(mtp_head) or not hasattr(value, "shape"):
                continue
            if value.ndim == 0 or int(value.shape[0]) % int(args.tp_size):
                raise ValueError(f"MTP head is not TP-shardable: {name} shape={tuple(value.shape)}")
            part = int(value.shape[0]) // int(args.tp_size)
            weights[name] = value.narrow(0, int(args.tp_rank) * part, part).contiguous()
    return weights


class _Performance:
    """Synchronized call timings; all diagnostic IO stays outside call timers."""

    def __init__(self, kind, rank, device, output, started, enabled=True):
        self.kind, self.rank, self.device = kind, rank, device
        self.output, self.started = output, started
        self.enabled = enabled
        self.calls = []
        self.precompile_s = 0.0
        self.setup_s = None
        self.inference_loop_s = None
        self.memory = None

    def record(self, elapsed_s, phase, step, event, *, rows=None, spec_steps=1, timing_source=None):
        if not self.enabled:
            return
        self.calls.append(dict(phase=phase, step=step,
                               elapsed_s=elapsed_s,
                               cache_reused=event["cache_reused"],
                               rows=rows, spec_steps=spec_steps,
                               timing_source=timing_source))

    def _memory_stats(self):
        import resource
        import torch

        def peak(name):
            function = getattr(torch.npu, name, None)
            return int(function(self.device)) if function is not None else None

        return dict(
            npu_peak_allocated_bytes=peak("max_memory_allocated"),
            npu_peak_reserved_bytes=peak("max_memory_reserved"),
            host_peak_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
        )

    def save(self):
        if not self.enabled:
            return
        _json(self.output / "performance.json", dict(
            version=2, kind=self.kind, rank=self.rank, device=self.device,
            worker_before_cleanup_s=time.perf_counter() - self.started,
            setup_s=self.setup_s, precompile_s=self.precompile_s,
            inference_loop_s=self.inference_loop_s, calls=self.calls,
            **(self.memory if self.memory is not None else self._memory_stats()),
        ))


def _device_timed_call(torch, call, *, enabled=True, trace_rank=None, collective_barrier=False):
    """Synchronize *call*, optionally measuring it with two NPU events."""
    seq = None
    if trace_rank is not None:
        with _REPLAY_SEQ_LOCK:
            seq = _REPLAY_SEQ.get(trace_rank, 0) + 1
            _REPLAY_SEQ[trace_rank] = seq
        _emit_replay_marker(trace_rank, "BEGIN", seq)
    event_type = getattr(torch.npu, "Event", None) if enabled else None
    if event_type is not None:
        begin = event_type(enable_timing=True)
        end = event_type(enable_timing=True)
        begin.record()
    elif enabled:
        started = time.perf_counter()
    value = call()
    if event_type is not None:
        end.record()
    torch.npu.synchronize()
    if event_type is not None:
        elapsed, source = begin.elapsed_time(end) / 1000.0, "npu_event"
    elif enabled:
        elapsed, source = time.perf_counter() - started, "host_fallback"
    else:
        elapsed, source = None, None
    if trace_rank is not None:
        _emit_replay_marker(trace_rank, "END", seq)
    if collective_barrier:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            dist.barrier()
    return value, elapsed, source


def _run_mtp_round(kind, rank, step, conditions, runner, mtp_args, cache_info,
                   request, rope, device, bridge, output, outputs, replay, history, performance):
    """Exercise BlockRT's public phase/sequence ABI as a temporary caller.

    Commit the current target rows to NextN before drafting. The next target
    call uses Golden's target token, irrespective of these proposals; KV
    lengths hide the previous speculative suffix until it is overwritten.
    """
    import torch

    prefix, phase_name, _ = _mtp_names(step)
    retain_storage = conditions["scope"] == "boundaries"
    fixture = {name: value.to(device).contiguous() for name, value in request.items()}

    def invalidate():
        if kind == "td":
            runner.clear_mtp_graph_cache()
        else:
            runner.clear_graph_cache()
        history.invalidate_mtp()

    def prepare(ids, positions, hidden, infos, steps):
        return replay.prepare_mtp(
            ids, positions, hidden, infos, steps,
            invalidate=invalidate)

    def graph_key(ids, infos, steps):
        return ("mtp", ids.numel(), steps,
                tuple(_batch_key(info.index_rope_positions, info) for info in infos))

    def snapshot(values):
        outputs.update({prefix + name: value.detach().cpu().clone()
                        for name, value in values.items()})

    def boundaries(stage, key, graph, count, info):
        if not retain_storage:
            return
        if kind == "td":
            cur_boundaries = _mtp_boundaries(kind, runner, bridge, mtp_args, count)
        else:
            # Golden layer diagnostics describe the last capture. Save tensor
            # views per graph so replay reads this graph's live storage instead.
            boundary_key = (key, id(graph))
            if boundary_key not in history.boundaries:
                history.boundaries[boundary_key] = _mtp_boundaries(
                    kind, runner, bridge, mtp_args, count)
            cur_boundaries = history.boundaries[boundary_key]
        snapshot({stage + "." + name: value
                  for name, value in cur_boundaries.items()})
        snapshot({stage + "." + name: value
                  for name, value in _normalization_boundaries(kind, graph).items()})
        for offset in range(int(mtp_args.num_nextn_predict_layers)):
            layer = int(mtp_args.num_hidden_layers) + offset
            snapshot({f"{stage}.model.layers.{layer}.kv_cache_bytes":
                      info.k_cache[layer].view(torch.uint8)})

    info = _step_info(cache_info, rope, fixture["prefill_positions"], device)
    print(f"[MTP_PHASE] kind={kind} rank={rank} round={step} rows={fixture['prefill_ids'].numel()}", flush=True)

    def phase_forward():
        ids, positions, hidden, infos = prepare(
            fixture["prefill_ids"], fixture["prefill_positions"], fixture["prefill_hidden"], (info,), 1)
        extra = {"capture_boundaries": retain_storage} if kind == "td" else {}
        phase = runner.forward_mtp_phase(phase_name, infos[0], ids, positions, hidden, **extra)
        return phase, ids, infos

    trace_rank = rank if kind == "td" else None
    multi_rank = int(conditions.get("physical_tp_size", 1)) > 1
    with torch.no_grad():
        (phase, ids, infos), elapsed_s, source = _device_timed_call(
            torch, phase_forward, enabled=performance.enabled, trace_rank=trace_rank,
            collective_barrier=multi_rank)
    key = graph_key(ids, infos, 1)
    graph = _mtp_graph(kind, runner, phase.hidden_states)
    history.record(step, phase_name, key, graph)
    performance.record(elapsed_s, phase_name, step, history.events[-1], rows=ids.numel(), timing_source=source)
    snapshot({phase_name + "_hidden": phase.hidden_states})
    boundaries(phase_name, key, graph, ids.numel(), infos[0])

    infos = tuple(_step_info(cache_info, rope, fixture["positions"] + index, device)
                  for index in range(conditions["mtp_steps"]))
    spec_steps = conditions["mtp_steps"]
    print(f"[MTP_SEQUENCE] kind={kind} rank={rank} round={step} "
          f"rows={fixture['input_ids'].numel()} steps={spec_steps}", flush=True)

    def sequence_forward():
        ids, positions, hidden, fixed_infos = prepare(
            fixture["input_ids"], fixture["positions"], fixture["previous_hidden_states"], infos, spec_steps)
        extra = {"capture_boundaries": retain_storage} if kind == "td" else {}
        draft = runner.forward_mtp_sequence(
            "mtp_decode", fixed_infos[0], ids, positions, hidden, spec_steps,
            next_batch_infos=fixed_infos[1:], **extra)
        return draft, ids, fixed_infos

    with torch.no_grad():
        (draft, ids, infos), elapsed_s, source = _device_timed_call(
            torch, sequence_forward, enabled=performance.enabled, trace_rank=trace_rank,
            collective_barrier=multi_rank)
    key = graph_key(ids, infos, spec_steps)
    graph = _mtp_graph(kind, runner, draft.final_hidden_states)
    history.record(step, "mtp_sequence", key, graph)
    performance.record(elapsed_s, "mtp_sequence", step, history.events[-1], rows=ids.numel(),
                       spec_steps=spec_steps, timing_source=source)
    snapshot(dict(mtp_final_hidden=draft.final_hidden_states,
                  mtp_final_positions=draft.final_positions))
    # The one-step API returns unwritten token placeholders, not samples.
    if conditions["mtp_steps"] > 1:
        snapshot({"mtp_tokens": draft.token_ids})
    if draft.first_topk_indices is not None:
        snapshot({"mtp_first_topk": draft.first_topk_indices.reshape(1, 1, -1)})
    if draft.step_logits is not None:
        snapshot({f"mtp_logits_{index}": value for index, value in enumerate(draft.step_logits)})
    boundaries("mtp_sequence", key, graph, ids.numel(), infos[0])
    if retain_storage:
        snapshot({"mtp_sequence.attention." + name: getattr(infos[0], name)
                  for name in ("q_seq_len", "kv_seq_len", "block_tables")})
        snapshot(_mtp_attention_boundaries(kind, graph))


def _fused_mtp_request(ids, positions, hidden, previous, steps, *, selection=None):
    """Use the current verify window as the fused MTP input.

    In verify-shaped diagnostics the target call already contains the complete
    ``steps + 1`` row window.  Do not concatenate a previous window: that
    would turn an 8-row verify request into a 15-row MTP request for the
    default 7-step configuration.
    """
    import torch

    rows = dict(prefill_ids=ids.detach().to("cpu", dtype=torch.int32),
                prefill_positions=positions.detach().to("cpu", dtype=torch.int32),
                prefill_hidden=hidden.detach().cpu())
    if selection is not None:
        rows["selection"] = torch.tensor([selection], dtype=torch.int64)
    if previous is None:
        # Prefill supplies a long prefix. Keep its last verify window for the
        # measured fused graph and retain the prefix before that window for
        # the unmeasured MTP cache warmup.
        return {
            **{name: value[-(steps + 1):].clone() for name, value in rows.items() if name != "selection"},
            **{"seed_" + name: value[:-(steps + 1)].clone() for name, value in rows.items() if name != "selection"},
            **({"selection": rows["selection"]} if selection is not None else {}),
        }
    width = steps + 1
    if any(value.shape[0] != width for name, value in rows.items() if name != "selection"):
        raise ValueError(f"verify-shaped fused MTP expects {width} target rows")
    return rows


def _prepare_fused_mtp_inputs(request, cache_info, rope, device, steps, replay, invalidate):
    import torch

    positions = request["prefill_positions"]
    selection = request.get("selection", torch.tensor([steps], dtype=torch.int64))
    selected = positions.index_select(0, selection.long())
    step_positions = (positions, *(selected + index for index in range(1, steps)))
    ids = request["prefill_ids"].to(device)
    hidden = request["prefill_hidden"].to(device)
    selection = selection.to(device)
    pages = (next(t for t in cache_info.k_cache if t is not None).shape[0] - 1
             if not cache_info.v_cache else FUSED_MTP_PAGE_COUNT)
    infos = tuple(_step_info(cache_info, rope, pos, device, table_width=pages)
                  for pos in step_positions)
    ids, positions, hidden, selection, infos = replay.prepare_fused_mtp(
        ids, positions.to(device), hidden, selection, infos, invalidate=invalidate)
    return dict(first_batch_info=infos[0], input_ids=ids, positions=positions,
                target_hidden_states=hidden, token_indices_to_sample=selection,
                num_spec_steps=steps, next_batch_infos=infos[1:])


def _prepare_fused_mtp_prefix(runner, cache_info, rope, device, request, replay, invalidate,
                              *, prepare_only, dump_dir=None, capture_boundaries=False):
    import torch

    del dump_dir
    positions = request["seed_prefill_positions"]
    info = _step_info(cache_info, rope, positions, device)
    ids, positions, hidden, (info,) = replay.prepare_mtp(
        request["seed_prefill_ids"].to(device), positions.to(device),
        request["seed_prefill_hidden"].to(device), (info,), 1, invalidate=invalidate)
    if prepare_only:
        sample_idx = torch.arange(ids.numel(), dtype=torch.int64, device=ids.device)
        extra = {"capture_boundaries": capture_boundaries} if capture_boundaries else {}
        return runner.prepare_mtp_sequence(info, ids, positions, hidden, sample_idx, 1, **extra)
    extra = {"capture_boundaries": capture_boundaries} if capture_boundaries else {}
    return runner.forward_mtp_phase("mtp_prefill", info, ids, positions, hidden, **extra)


def _run_fused_mtp_round(kind, rank, step, conditions, runner, cache_info, request,
                         rope, device, output, outputs, replay, history, performance, observer):
    import torch

    def invalidate():
        if kind == "td":
            runner.clear_mtp_graph_cache()
        else:
            runner.clear_graph_cache()
        history.invalidate_mtp()

    steps = conditions["mtp_steps"]
    key = ("mtp", FUSED_MTP_PHASE, steps)
    retain_storage = conditions["scope"] == "boundaries"
    options = _prepare_fused_mtp_inputs(request, cache_info, rope, device, steps, replay, invalidate)
    options["return_step_logits"] = retain_storage
    if kind == "td":
        options["capture_boundaries"] = retain_storage

    def forward():
        return runner.forward_mtp_fused_extend(**options)

    trace_rank = rank if kind == "td" else None
    multi_rank = int(conditions.get("physical_tp_size", 1)) > 1
    with torch.no_grad():
        if step == 0:
            prefix_dump = output / "mtp_prefix_graphs" if kind == "td" and retain_storage else None
            print(f"[MTP_PREFIX] kind={kind} rank={rank}", flush=True)
            seed = None
            if request["seed_prefill_ids"].numel():
                seed, _, _ = _device_timed_call(
                    torch, lambda: _prepare_fused_mtp_prefix(
                        runner, cache_info, rope, device, request, replay, invalidate,
                        prepare_only=False, dump_dir=prefix_dump,
                        capture_boundaries=(kind == "td" and retain_storage)),
                    enabled=False, trace_rank=trace_rank, collective_barrier=multi_rank)
            if retain_storage and seed is not None:
                seed_graph = _mtp_graph(kind, runner, seed.hidden_states)
                seed_boundaries = _mtp_attention_boundaries(kind, seed_graph)
                if len(seed_boundaries) != len(MTP_ATTENTION_BOUNDARIES):
                    raise RuntimeError("expected one attention invocation in the MTP prefix graph")
                outputs.update({"mtp_prefill." + name: value.detach().cpu().clone()
                                for name, value in seed_boundaries.items()})
            print(f"[MTP_FUSED_EXTEND_WARMUP] kind={kind} rank={rank}", flush=True)
            warm, _, _ = _device_timed_call(
                torch, forward, enabled=False, trace_rank=trace_rank, collective_barrier=multi_rank)
            warm_graph = _mtp_graph(kind, runner, warm.final_hidden_states, fused=True)
            previous = history.identities.get(key)
            history.prepared(key, warm_graph)
            if previous is not None and previous != history.identities[key]:
                raise AssertionError("fused extend did not use the prepared Session")
        if hasattr(observer, "prepare_capture"):
            observer.prepare_capture(torch, phase=FUSED_MTP_PHASE, step=step)
        draft, elapsed, source = _device_timed_call(
            torch, forward, enabled=performance.enabled, trace_rank=trace_rank,
            collective_barrier=multi_rank)
    graph = _mtp_graph(kind, runner, draft.final_hidden_states, fused=True)
    history.record(step, FUSED_MTP_PHASE, key, graph)
    performance.record(elapsed, FUSED_MTP_PHASE, step, history.events[-1],
                       rows=steps + 1, spec_steps=steps, timing_source=source)
    if performance.enabled and request.get("selection") is not None:
        performance.calls[-1].update(selection=int(request["selection"].item()),
                                     kv_length=int(request["prefill_positions"][-1]) + 1)
    if observer is not None and hasattr(observer, "mtp_fused_extend_complete"):
        observer.mtp_fused_extend_complete(step=step, rows=steps + 1, builder=graph)
    prefix = _mtp_names(step)[0]
    if draft.first_topk_indices is None:
        raise RuntimeError("fused MTP requires first_topk_indices for output validation")
    values = (draft.token_ids, draft.first_hidden_states,
              draft.first_topk_indices.reshape(1, 1, -1),
              draft.final_hidden_states, draft.final_positions)
    outputs.update({prefix + name: tensor.detach().cpu().clone()
                    for name, tensor in zip(FUSED_MTP_OUTPUTS, values, strict=True)})
    for index, logits in enumerate(draft.step_logits or ()):
        outputs[f"{prefix}mtp_logits_{index}"] = logits.detach().cpu().clone()
    if retain_storage:
        boundaries = _mtp_attention_boundaries(kind, graph)
        if len(boundaries) != steps * len(MTP_ATTENTION_BOUNDARIES):
            raise RuntimeError(f"expected one MTP attention boundary per draft step, got {len(boundaries)} tensors")
        outputs.update({prefix + name: value.detach().cpu().clone()
                        for name, value in boundaries.items()})
        outputs.update({prefix + FUSED_MTP_PHASE + "." + name: value.detach().cpu().clone()
                        for name, value in _normalization_boundaries(kind, graph).items()})
    return draft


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
        "lifecycle": _hash(root / "lifecycle.json"),
    }
    _json(root / "manifest.json", manifest)

def _precompile_td_dispatches(model, conditions, reference, rank, ids, positions,
                             info, mtp_info, rope, device, replay, mtp_replay, history,
                             *, dump_root=None):
    """Prepare each executable layout without running target or NextN graphs.

    Use the saved request trace when available. The fused MTP trace producer
    prepares with placeholder values of the same layout. Both use the caller's
    fixed replay buffers and leave KV contents untouched.
    """
    import torch

    seen, reports = set(), []

    def prepare(label, signature, build):
        if signature in seen:
            return
        print(f"[TD_PRECOMPILE_BEGIN] rank={rank} kind={label}", flush=True)
        report = build()
        seen.add(signature)
        reports.append(dict(kind=label, **report))
        print("[TD_PRECOMPILE_DONE] " + json.dumps(dict(rank=rank, kind=label, **report)), flush=True)

    fused_mtp = conditions.get("mtp_fused_extend", False)
    if reference is None and not fused_mtp:
        raise ValueError("preparing split MTP and target requires a reference trace")
    rank_root = reference / f"rank_{rank}" if reference is not None else None
    schedule = serving_schedule(conditions)
    for step in range(conditions["decode_steps"] + 1):
        prefix, phase_name, mtp_request_name = _mtp_names(step)
        if step:
            if rank_root is not None:
                request = torch.load(rank_root / f"decode_{step - 1}_request.pt",
                                     map_location="cpu", weights_only=True)
                ids, positions = (request[name].to(device) for name in ("input_ids", "positions"))
            else:
                width = schedule.verify_width if schedule else 1
                ids = ids.new_zeros((width,))
                start = schedule.prefix(step - 1) if schedule else len(conditions["tokens"]) + step - 1
                positions = torch.arange(start, start + width, dtype=positions.dtype, device=device)
            info = _step_info(info, rope, positions, device,
                              table_width=schedule.pages if schedule else None)
        retain_storage = conditions["scope"] == "boundaries"

        def build_target():
            fixed_ids, fixed_positions, fixed_info = replay.prepare(
                ids, positions, info, invalidate=model.clear_target_graph_cache)
            report = model.prepare_forward_graph(
                fixed_ids, fixed_positions, info=fixed_info, capture_boundaries=retain_storage)
            return dict(**report, prepared_graph=history.prepared(
                ("target", _batch_key(fixed_ids, fixed_info)), model.last_prepared_image))

        prepare("target", ("target", str(ids.dtype), str(positions.dtype), _batch_key(ids, info)),
                build_target)
        if not conditions["mtp_steps"]:
            continue
        if fused_mtp:
            steps = conditions["mtp_steps"]
            if step == 0:
                if rank_root is not None:
                    request = torch.load(rank_root / mtp_request_name, map_location="cpu", weights_only=True)
                else:
                    hidden = torch.zeros((ids.numel(), model.mtp_args.hidden_size), dtype=torch.bfloat16)
                    request = _fused_mtp_request(ids, positions, hidden, None, steps)
                if request["seed_prefill_ids"].numel():
                    prepare("mtp_prefix", ("mtp_prefix",), lambda: _prepare_fused_mtp_prefix(
                        model, mtp_info, rope, device, request, mtp_replay,
                        model.clear_mtp_graph_cache, prepare_only=True,
                        capture_boundaries=retain_storage))

                def build_fused():
                    options = _prepare_fused_mtp_inputs(
                        request, mtp_info, rope, device, steps, mtp_replay, model.clear_mtp_graph_cache)
                    report = model.forward_mtp_fused_extend(
                        **options, prepare_only=True, return_step_logits=retain_storage,
                        capture_boundaries=retain_storage)
                    key = ("mtp", FUSED_MTP_PHASE, steps)
                    return dict(**report, prepared_graph=history.prepared(key, model.last_prepared_image))

                prepare(FUSED_MTP_PHASE, (FUSED_MTP_PHASE, steps), build_fused)
            continue
        request = torch.load(rank_root / mtp_request_name, map_location="cpu", weights_only=True)
        for label, steps, names in (
            ("mtp_phase", 1, ("prefill_ids", "prefill_positions", "prefill_hidden")),
            ("mtp_sequence", conditions["mtp_steps"], ("input_ids", "positions", "previous_hidden_states")),
        ):
            mtp_ids, mtp_positions, hidden = (request[name].to(device) for name in names)
            infos = tuple(_step_info(mtp_info, rope, mtp_positions + index, device)
                          for index in range(steps))
            signature = ("mtp", steps, str(mtp_ids.dtype), str(mtp_positions.dtype),
                         tuple(_batch_key(i.index_rope_positions, i) for i in infos))

            def build():
                fixed_ids, fixed_positions, fixed_hidden, fixed_infos = mtp_replay.prepare_mtp(
                    mtp_ids, mtp_positions, hidden, infos, steps,
                    invalidate=model.clear_mtp_graph_cache)
                sample_idx = torch.arange(fixed_ids.numel(), dtype=torch.int64, device=fixed_ids.device)
                report = model.prepare_mtp_sequence(
                    fixed_infos[0], fixed_ids, fixed_positions, fixed_hidden,
                    sample_idx, steps,
                    next_batch_infos=fixed_infos[1:],
                    capture_boundaries=retain_storage)
                key = ("mtp", fixed_ids.numel(), steps,
                       tuple(_batch_key(i.index_rope_positions, i) for i in fixed_infos))
                return dict(**report, prepared_graph=history.prepared(key, model.last_prepared_image))

            prepare(label, signature, build)
    return reports


def _seed_serving_kv(infos, conditions, output, reference):
    """Repeat Golden's short-prefill records into an identically packed prefix.

    Copy at most 128 rows at a time. Never build an [xtokens, hidden] model
    graph or allocate a second physical KV pool. FP8 payload, BF16 RoPE and
    embedded FP32 scales are copied as bytes, preserving their native ABI.
    """
    import torch
    prefix = conditions["kv_prefix_tokens"]
    count = len(conditions["tokens"])
    path = output / "kv-seed.pt"
    seed = torch.load(reference / "kv-seed.pt", map_location="cpu", weights_only=True) if reference else {}
    for role, info in zip(("target", "nextn"), infos):
        for name in ("k_cache", "index_k_buffer", "index_k_scale_buffer"):
            for index, value in enumerate(getattr(info, name)):
                if value is None:
                    continue
                raw = value.view(torch.uint8) if value.dtype == torch.float8_e4m3fn else value
                rows = raw.reshape(-1, raw.shape[-1])
                key = f"{role}.{name}.{index}"
                if reference is None:
                    seed[key] = rows[128:128 + count].cpu().clone()
                template = seed[key].to(value.device)
                for begin in range(0, prefix, 128):
                    end = min(begin + 128, prefix)
                    indices = torch.arange(begin, end, device=value.device) % count
                    rows[128 + begin:128 + end].copy_(template.index_select(0, indices))
    torch.save(seed, path)
    torch.npu.synchronize()
    _json(output / "kv-seed.json", dict(
        real_prefill_tokens=count, kv_prefix_tokens=prefix,
        content="Golden short-prefill packed records repeated by logical slot; synthetic, not long-prefill values",
        source=str(reference / "kv-seed.pt" if reference else path),
        layout={role: {name: [dict(shape=list(t.shape), stride=list(t.stride()), dtype=str(t.dtype))
                             for t in getattr(info, name) if t is not None]
                       for name in ("k_cache", "index_k_buffer", "index_k_scale_buffer")}
                for role, info in zip(("target", "nextn"), infos)}))


def _kv_storage(infos):
    """Describe physical KV storage, deduplicating views without copying data."""
    stores = {}

    def visit(value):
        if hasattr(value, "untyped_storage"):
            storage = value.untyped_storage()
            stores[(str(value.device), storage.data_ptr())] = storage.nbytes()
        elif isinstance(value, (tuple, list)):
            for item in value:
                visit(item)

    for info in infos:
        for name in _ReplayInputs._CACHE_BINDING_FIELDS:
            visit(getattr(info, name, None))
    return tuple(sorted((device, address, size) for (device, address), size in stores.items()))


def _kv_prefix_samples(infos):
    import torch
    return [value.view(torch.uint8).reshape(-1, value.shape[-1] * value.element_size())[128, :128].cpu().clone()
            for info in infos for name in ("k_cache", "index_k_buffer", "index_k_scale_buffer")
            for value in getattr(info, name) if value is not None]
# The local fixture configures the external Golden package and expands the
# checkpoint. Normal model launches use the public provider interfaces.
if __package__:
    from .glm52_local_fixture import _disable_blockrt_communication, _install_logical_local_loader
else:
    from glm52_local_fixture import _disable_blockrt_communication, _install_logical_local_loader


def _worker(args, *, observer=None, audit_outputs=False):
    worker_started = time.perf_counter()
    if args.worker == "blockrt":
        sys.path.insert(0, str(args.runtime_home / "python"))
    import torch
    import torch_npu
    import torch.distributed as dist

    bridge = _bridge()
    rank, size = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    state = json.loads((args.case_dir / "state.json").read_text(encoding="utf-8"))
    conditions, key = state["conditions"], state["key"]
    fused_mtp = conditions.get("mtp_fused_extend", False)
    use_reference = args.worker == "td" and args.reference_case is not None
    schedule = serving_schedule(conditions)
    if args.worker == "td" and not use_reference and not fused_mtp:
        raise ValueError("TD workers require a reference trace outside fused MTP")
    physical_tp = int(conditions.get("physical_tp_size", conditions["tp_size"]))
    if size != physical_tp:
        raise ValueError("worker WORLD_SIZE differs from cached request")
    device_id = args.device_id + int(os.environ.get("LOCAL_RANK", 0))
    device = f"npu:{device_id}"
    torch.npu.set_device(device_id)
    if args.performance:
        torch.npu.reset_peak_memory_stats(device)
    output = args.result_dir / f"rank_{rank}"
    output.mkdir(parents=True, exist_ok=True)
    performance = _Performance(
        args.worker, rank, device, output, worker_started, enabled=args.performance)
    checkpoint = json.loads((args.case_dir / "config.json").read_text(encoding="utf-8"))
    request = torch.load(args.case_dir / "request.pt", map_location="cpu", weights_only=True)
    device_rope = {name: value.to(device) for name, value in request["rope"].items()}
    kind = args.worker
    logical_tp = int(conditions["tp_size"])
    ep_size = int(conditions.get("ep_size", 1))
    if ep_size > 1 and logical_tp != 1:
        raise ValueError("EP requires logical TP=1")
    ep_rank = rank if ep_size > 1 else 0
    tp_rank = 0 if ep_size > 1 else rank
    logical_layers = None
    if conditions.get("disable_communication"):
        if size != 1:
            raise ValueError("--disable-comm requires one physical rank")
        if conditions["layers"] > int(checkpoint["num_hidden_layers"]):
            logical_layers = int(conditions["layers"])
        print(f"[LOGICAL_LOCAL] physical_ranks=1 logical_tp={logical_tp} "
              f"logical_layers={conditions['layers']} device_id={device_id} "
              f"communication=disabled", flush=True)
    model_args = _model_args(
        kind, checkpoint, conditions["layers"], logical_tp, tp_rank,
        ep_size=ep_size, ep_rank=ep_rank)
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
        if conditions.get("disable_communication"):
            _disable_blockrt_communication()
    else:
        from triton_dist.mega_kernel_ascend.models_blade.models.glm5_2 import (
            ForwardBatchInfo,
            Glm52TargetRuntime,
        )
        from triton_dist.mega_kernel_ascend.models_blade.target import TargetSpec
    if conditions["mtp_steps"]:
        _mtp_weight_loader(kind)
    dist.init_process_group(
        "hccl", init_method="env://" if size > 1 else f"tcp://127.0.0.1:{_port()}", rank=rank, world_size=size
    )
    if kind == "blockrt" and conditions.get("disable_communication") and logical_tp != size:
        dist.get_world_size = lambda group=None: logical_tp
        dist.get_rank = lambda group=None: rank
    model = draft_runner = draft_model = None
    graph = info = first = None
    weights = mtp_weights = None
    shmem_initialized = False
    td_shmem_arena = None
    try:
        if kind == "blockrt":
            if size > 1 and not conditions.get("disable_communication"):
                from blockrt.dist.utils import init_shemm

                init_shemm(rank, size)
                shmem_initialized = True
            if logical_layers is not None:
                _install_logical_local_loader(kind, checkpoint, args.model_path, logical_layers)
                from blockrt.models.glm_5_2.weight_loader import load_glm5_2_weights
            weights = _random_checkpoint().load_weights(
                load_glm5_2_weights, args.model_path, model_args, device=device,
                tp_size=logical_tp, tp_rank=tp_rank,
                ep_size=ep_size, ep_rank=ep_rank)
            model = Glm52MegaKernel(
                model_args, weights, tp_size=logical_tp, tp_rank=tp_rank,
                ep_size=ep_size, ep_rank=ep_rank)
        else:
            if size > 1 and not conditions.get("disable_communication"):
                from triton_dist.mega_kernel_ascend.models_blade.runtime import SymmetricShmemArena

                td_shmem_arena = SymmetricShmemArena.create_aclshmem(rank, size, device)
            model = Glm52TargetRuntime.from_checkpoint(
                str(args.model_path),
                target=TargetSpec.from_name(args.hardware),
                layers=conditions["layers"],
                tp_size=logical_tp,
                tp_rank=tp_rank,
                ep_size=ep_size,
                ep_rank=ep_rank,
                device=device,
                execution_backend=args.execution_backend,
                rope_tables=request["rope"],
                disable_communication=conditions.get("disable_communication", False),
                op_providers=_resolve_op_backends(args.op_backends),
                shmem_heap=td_shmem_arena,
                cache_dir=str(output / "exports"),
            )
        batch_request = {
            "input_ids": request["input_ids"],
            "positions": request["positions"],
            "sin": request["rope"]["sin"],
            "cos": request["rope"]["cos"],
            "index_rope": request["rope"]["index_rope"],
        }
        config = _model_dict(model_args)
        info, ids, positions = bridge._batch(config, batch_request, ForwardBatchInfo, device,
                                           min_cache_blocks=schedule.pages + 1 if schedule else 0)
        if schedule:
            info.v_cache = []
            info = _step_info(info, device_rope, positions, device)
        outputs, requests = {}, []
        if conditions["mtp_steps"]:
            mtp_args = _mtp_model_args(
                kind, checkpoint, conditions, logical_tp, tp_rank,
                ep_size=ep_size, ep_rank=ep_rank)
            if args.mtp_model_path is None:
                raise ValueError("MTP worker requires the NextN-only checkpoint prepared by its parent")
            mtp_weights = _mtp_weights(kind, mtp_args, args.mtp_model_path, device)
            mtp_config = _model_dict(mtp_args)
            # Allocate only NextN caches; prepend empty slots for original
            # checkpoint layer indices, never reuse target-model cache storage.
            mtp_config["num_hidden_layers"] = mtp_args.num_nextn_predict_layers
            first, _, _ = bridge._batch(
                mtp_config, batch_request, ForwardBatchInfo, device,
                min_cache_blocks=schedule.pages + 1 if schedule else FUSED_MTP_PAGE_COUNT if fused_mtp else 0)
            if schedule:
                first.v_cache = []
                first = _step_info(first, device_rope, positions, device)
            for name in ("k_cache", "v_cache", "index_k_buffer", "index_k_scale_buffer"):
                if schedule and name == "v_cache":
                    continue
                setattr(first, name, [None] * mtp_args.num_hidden_layers + list(getattr(first, name)))
            if kind == "blockrt":
                import inspect
                from blockrt.models.glm_5_2.glm5_2 import Glm52MTPMegaKernel

                mtp_weights["model.embed_tokens.weight"] = weights["model.embed_tokens.weight"]
                mtp_init_params = inspect.signature(Glm52MTPMegaKernel.__init__).parameters
                mtp_kwargs = {"tp_size": logical_tp, "tp_rank": tp_rank}
                if "ep_size" in mtp_init_params:
                    mtp_kwargs["ep_size"] = ep_size
                    mtp_kwargs["ep_rank"] = ep_rank
                elif ep_size != 1:
                    raise RuntimeError(f"Glm52MTPMegaKernel does not support ep_size={ep_size}")
                draft_model = Glm52MTPMegaKernel(mtp_args, mtp_weights, **mtp_kwargs)
                if schedule:
                    if __package__:
                        from .glm52_golden_compat import _configure_golden_fused_pages
                    else:
                        from glm52_golden_compat import _configure_golden_fused_pages
                    _json(output / "golden-page-compatibility.json", _configure_golden_fused_pages(schedule.pages))
                # Use only the public MTP facade.  Graph construction,
                # callback selection, workspace preparation and cache
                # ownership belong to Glm52MTPMegaKernel.
                draft_runner = draft_model
                if fused_mtp and not callable(getattr(draft_runner, "forward_mtp_fused_extend", None)):
                    raise RuntimeError("Golden runtime must provide forward_mtp_fused_extend")
            else:
                # Share the target's prepared parameter storage and symmetric
                # allocator; use full checkpoint indices only for MTP capture.
                draft_runner = model
                model.mtp_load_weights(mtp_weights, model_args=mtp_args)
        performance.setup_s = time.perf_counter() - worker_started
        # Prebuild and inference must share the same fixed caller buffers.
        # Golden and TD use this same staging and identity protocol.
        replay_inputs = _ReplayInputs()
        mtp_replay = _ReplayInputs()
        history = _LaunchHistory(kind, rank, output)
        precompile_started = time.perf_counter()
        if kind == "td" and args.precompile_dispatch:
            with torch.no_grad():
                reports = _precompile_td_dispatches(
                    model, conditions, args.reference_case, rank, ids, positions,
                    info, first if conditions["mtp_steps"] else None, device_rope, device,
                    replay_inputs, mtp_replay, history,
                    dump_root=output if conditions["scope"] == "boundaries" else None)
            model.freeze()
            _json(output / "precompile.json", reports)
            print(f"[TD_PRECOMPILE_READY] rank={rank} layouts={len(reports)} frozen=true", flush=True)
        performance.precompile_s = time.perf_counter() - precompile_started
        kv_storage = _kv_storage((info, first)) if schedule else ()
        session_trace = []
        # Keep reference requests in memory so disk I/O does not occur in
        # the decode/MTP hot loop. Requests are persisted after inference.
        reference_decode = {}
        reference_mtp = {}
        if use_reference:
            reference_rank = args.reference_case / f"rank_{rank}"
            for decode_step in range(conditions["decode_steps"]):
                reference_decode[decode_step] = torch.load(
                    reference_rank / f"decode_{decode_step}_request.pt",
                    map_location="cpu", weights_only=True)
            if conditions["mtp_steps"]:
                for mtp_step in range(conditions["decode_steps"] + 1):
                    _, _, request_name = _mtp_names(mtp_step)
                    reference_mtp[mtp_step] = torch.load(
                        reference_rank / request_name,
                        map_location="cpu", weights_only=True)
        pending_requests = {}
        previous_mtp_request = None
        previous_draft = None
        kv_trace = []
        kv_samples = None

        def invalidate_target():
            if kind == "td":
                model.clear_target_graph_cache()
            else:
                model.clear_graph_cache()
            history.invalidate_target()

        inference_started = time.perf_counter()
        decode_width = (conditions["mtp_steps"] + 1
                        if conditions.get("verify_shaped_decode") and conditions["mtp_steps"] else 1)
        for step in range(conditions["decode_steps"] + 1):
            prefix = "" if step == 0 else f"decode_{step - 1}."
            if step:
                if not use_reference:
                    if schedule:
                        ids = torch.cat((logits[schedule.accepted(step - 2) - 1:][:1].argmax(-1).int()
                                         if step > 1 else logits[-1:].argmax(-1).int(),
                                         previous_draft.token_ids.reshape(-1).int()))
                    else:
                        ids = logits[-decode_width:].argmax(dim=-1).to(torch.int32)
                    start = schedule.prefix(step - 1) if schedule else len(conditions["tokens"]) + (step - 1) * decode_width
                    positions = torch.arange(start, start + decode_width,
                                              dtype=torch.int64, device=device)
                else:
                    saved = reference_decode[step - 1]
                    ids, positions = saved["input_ids"].to(device), saved["positions"].to(device)
                info = _step_info(info, device_rope, positions, device,
                                  table_width=schedule.pages if schedule else None)
                name = f"decode_{step - 1}_request.pt"
                pending_requests[name] = {
                    "input_ids": ids.detach().cpu().clone(),
                    "positions": positions.detach().cpu().clone(),
                }
                requests.append(name)
            print(f"[FORWARD] kind={kind} rank={rank}/{size} phase={prefix or 'prefill'}", flush=True)
            retain_storage = conditions["scope"] == "boundaries"
            graph_dump = output / f"{prefix or 'prefill'}graphs" if retain_storage else None
            trace_rank = rank if kind == "td" else None

            def target_forward():
                fixed_ids, fixed_positions, fixed_info = replay_inputs.prepare(
                    ids, positions, info, invalidate=invalidate_target)
                if kind == "blockrt":
                    logits = model.forward(fixed_info, fixed_ids, fixed_positions, None, None)
                else:
                    logits = model.forward_batch(
                        fixed_ids, fixed_positions, info=fixed_info, capture_boundaries=retain_storage)
                return logits, fixed_ids, fixed_positions, fixed_info

            if step == 0 and args.performance:
                # Golden needs one unmeasured launch to finish graph/session
                # capture before the first measured replay. Besides keeping
                # the Prefill metric free of cold preparation, this keeps all TP ranks on
                # the same prepared-graph boundary before MTP can switch it.
                with torch.no_grad():
                    _device_timed_call(
                        torch, target_forward, enabled=False, trace_rank=trace_rank,
                        collective_barrier=(size > 1))
                print(f"[PREFILL_PREPARED] kind={kind} rank={rank}/{size}", flush=True)
            phase = "prefill" if step == 0 else "decode"
            with torch.no_grad():
                if hasattr(observer, "prepare_capture"):
                    observer.prepare_capture(torch, phase=phase, step=step)
                (logits, ids, positions, info), elapsed_s, source = _device_timed_call(
                    torch, target_forward, enabled=performance.enabled, trace_rank=trace_rank,
                    collective_barrier=(size > 1))
            history.record(step, phase,
                           ("target", _batch_key(ids, info)),
                           model.last_prepared_image if kind == "td" else model._last_graph)
            performance.record(elapsed_s, phase, step, history.events[-1],
                               rows=ids.numel(), timing_source=source)
            if schedule and performance.enabled:
                performance.calls[-1].update(kv_length=int(positions[-1]) + 1,
                                             block_table_width=schedule.pages,
                                             accepted_tokens=schedule.accepted(step - 1) if step else 0)
            if observer is not None:
                observer.target_complete(step=step, rows=ids.numel(),
                                         builder=model.last_prepared_image if kind == "td" else None)
            hidden = model.last_hidden_states if kind == "blockrt" else model.last_outputs["final_hidden"]
            outputs[prefix + "logits"] = logits.detach().cpu().clone()
            outputs[prefix + "final_hidden"] = hidden.detach().cpu().clone()
            if conditions["scope"] == "boundaries":
                boundaries = (
                    bridge._semantic_tensors(model, {**config, "_tokens": ids.numel()})
                    if kind == "blockrt"
                    else model.last_outputs
                )
                outputs.update({prefix + name: value.detach().cpu().clone() for name, value in boundaries.items()})
                graph = model if kind == "td" else model._last_graph
                outputs.update({prefix + name: value.detach().cpu().clone()
                                for name, value in _normalization_boundaries(kind, graph).items()})
                outputs.update({prefix + name: value.detach().cpu().clone()
                                for name, value in _indexer_boundaries(kind, graph).items()})
            if conditions["decode_steps"] > 0:
                kv_len = int(info.kv_seq_len[0].item())
                for layer_idx, k_cache in enumerate(info.k_cache):
                    if k_cache is None:
                        continue
                    outputs[prefix + f"model.layers.{layer_idx}.self_attn.kv_cache_valid_bytes"] = (
                        k_cache.view(torch.uint8).reshape(-1, k_cache.shape[-1])[:kv_len].detach().cpu().clone()
                    )
                    outputs[prefix + f"model.layers.{layer_idx}.self_attn.index_k_valid_bytes"] = (
                        info.index_k_buffer[layer_idx].view(torch.uint8)[:kv_len].detach().cpu().clone()
                    )
                    outputs[prefix + f"model.layers.{layer_idx}.self_attn.index_k_scale_valid"] = (
                        info.index_k_scale_buffer[layer_idx][:kv_len].detach().cpu().clone()
                    )
            if kind == "td" and args.execution_backend == "decentralized":
                active_experts_by_layer = {}
                for layer_idx in range(conditions["layers"]):
                    counts_key = prefix + f"model.layers.{layer_idx}.mlp.experts.counts"
                    if counts_key in outputs:
                        cum = outputs[counts_key].to(torch.int64).flatten()
                        diffs = cum - torch.cat([torch.zeros((1,), dtype=torch.int64), cum[:-1]])
                        active_experts_by_layer[str(layer_idx)] = int((diffs > 0).sum().item())
                session_trace.append({
                    "step": step,
                    "phase": "prefill" if step == 0 else "decode",
                    "kv_len": int(info.kv_seq_len[0].item()),
                    "runtime_report": model.runtime_report(),
                    "active_experts_by_layer": active_experts_by_layer,
                })
            if conditions["mtp_steps"]:
                _, _, request_name = _mtp_names(step)
                if use_reference:
                    mtp_request = reference_mtp[step]
                elif fused_mtp:
                    mtp_request = _fused_mtp_request(
                        ids, positions, hidden, previous_mtp_request, conditions["mtp_steps"],
                        selection=(schedule.accepted(step - 1) - 1 if step else schedule.verify_width - 1)
                        if schedule else None)
                    previous_mtp_request = mtp_request
                else:
                    mtp_request = _mtp_request(ids, positions, hidden, logits)
                pending_requests[request_name] = {
                    name: value.detach().cpu().clone() if torch.is_tensor(value) else value
                    for name, value in mtp_request.items()
                }
                requests.append(request_name)
                if fused_mtp:
                    previous_draft = _run_fused_mtp_round(
                        kind, rank, step, conditions, draft_runner, first, mtp_request,
                        device_rope, device, output, outputs, mtp_replay, history, performance, observer)
                    if schedule and step:
                        row = schedule.metadata(step - 1)
                        if positions.cpu().tolist() != row["verify_positions"]:
                            raise AssertionError("verify positions differ from the accepted KV schedule")
                        if info.slot_mapping.reshape(-1).cpu().tolist() != row["verify_slots"]:
                            raise AssertionError("verify physical slots differ from the paged KV schedule")
                        used = (row["verify_kv_length"] + 127) // 128
                        if info.block_tables[0, :used].cpu().tolist() != list(range(1, used + 1)):
                            raise AssertionError("verify page mapping differs from the SGLang fresh BS1 allocator")
                        if int(previous_draft.final_positions.reshape(-1)[0]) != row["recurrent_positions"][-1]:
                            raise AssertionError("MTP suffix did not start at the accepted row")
                        if _kv_storage((info, first)) != kv_storage:
                            raise AssertionError("persistent KV storage grew or changed during serving")
                        row["allocated_bytes"] = int(torch.npu.memory_allocated(device))
                        kv_trace.append(row)
                    if schedule and not step and conditions.get("kv_prefix_tokens"):
                        _seed_serving_kv((info, first), conditions, output,
                                         args.reference_case / f"rank_{rank}" if use_reference else None)
                    if schedule and not step:
                        kv_samples = _kv_prefix_samples((info, first))
                else:
                    _run_mtp_round(
                        kind, rank, step, conditions, draft_runner, mtp_args, first,
                        mtp_request, device_rope, device, bridge, output, outputs,
                        mtp_replay, history, performance)
        performance.inference_loop_s = time.perf_counter() - inference_started
        if performance.enabled:
            performance.memory = performance._memory_stats()
        for name, payload in pending_requests.items():
            torch.save(payload, output / name)
        history.finish(conditions)
        if schedule:
            unchanged = all(torch.equal(old, new) for old, new in zip(
                kv_samples, _kv_prefix_samples((info, first)), strict=True))
            if not unchanged:
                raise AssertionError("committed KV prefix sample was overwritten")
            _json(output / "kv-lifecycle.json", dict(
                version=1, output_tokens=schedule.output_tokens,
                accepted_tokens=sum(row["accepted_tokens"] for row in kv_trace),
                rounds=kv_trace, capacity=schedule.capacity, target_pages=schedule.pages,
                nextn_pages=schedule.pages, physical_pool_pages=schedule.pages + 1,
                kv_prefix_tokens=schedule.input_tokens,
                physical_kv_bytes=sum(item[2] for item in kv_storage),
                storage_count=len(kv_storage), storage_stable=True,
                prefix_samples_unchanged=unchanged,
                acceptance="fixed simulation including bonus; not a real acceptance measurement"))
        if schedule and conditions.get("kv_prefix_tokens"):
            requests.append("kv-seed.pt")
        if audit_outputs:
            _audit_outputs(output, outputs)
        if kind == "td" and args.execution_backend == "decentralized":
            _json(output / "decentralized_session_trace.json", session_trace)
        _save_outputs(output, key, rank, outputs, requests)
        if kind == "td" and args.execution_backend == "decentralized":
            forbidden = (
                "libaicpu_manager",
                "libmega",
                "libdefault_callback",
                "libskip_inactive_callback",
                "libprint_callback",
            )
            maps_text = Path("/proc/self/maps").read_text(encoding="utf-8", errors="replace")
            matched = sorted({
                line.strip().split()[-1]
                for line in maps_text.splitlines()
                if any(tok in line for tok in forbidden)
            })
            _json(output / "process_maps_audit.json", {
                "pid": os.getpid(),
                "execution_backend": args.execution_backend,
                "forbidden_patterns": list(forbidden),
                "forbidden_matches": matched,
                "clean": len(matched) == 0,
            })
            if matched:
                raise RuntimeError(f"Decentralized TD worker loaded forbidden AICPU/callback libs: {matched}")
            print(f"[PROC_MAPS_AUDIT] rank={rank} clean=true forbidden_matches=0", flush=True)
        print(f"[OUTPUT_DONE] kind={kind} rank={rank} tensors={len(outputs)} output={output}", flush=True)
    finally:
        # Persist partial timings on failure too. Peak allocator stats include
        # weights and caches; native ACL/SHMEM allocations are outside PyTorch.
        try:
            performance.save()
        except Exception as error:
            # A full disk or a transient filesystem failure must not prevent
            # native graph, SHMEM, and process-group cleanup. If the worker
            # already failed, keep that original exception as the result.
            print(f"[PERF_SAVE_FAILED] {type(error).__name__}: {error}",
                  file=sys.stderr, flush=True)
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
        if td_shmem_arena is not None:
            td_shmem_arena.close()
        dist.destroy_process_group()


def _compare_runs(actual, golden, key, size, atol, rtol, *, verbose=False):
    import torch
    if __package__:
        from .compare_glm5_2_outputs import (
            _boundary_order, compare_directories,
        )
    else:
        from compare_glm5_2_outputs import (
            _boundary_order, compare_directories,
        )

    summaries, failures = [], []
    for rank in range(size):
        root, reference = actual / f"rank_{rank}", golden / f"rank_{rank}"
        expected = json.loads((reference / "manifest.json").read_text(encoding="utf-8"))
        observed = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if expected["key"] != key or observed["key"] != key or expected["rank"] != rank or observed["rank"] != rank:
            raise ValueError("comparison request/cache identities differ")
        if expected.get("requests", {}).keys() != observed.get("requests", {}).keys():
            raise ValueError(f"rank {rank}: TD and Golden request sets differ")
        rows = []
        for name in expected.get("requests", {}):
            reference_input = torch.load(reference / name, map_location="cpu", weights_only=True)
            actual_input = torch.load(root / name, map_location="cpu", weights_only=True)
            try:
                torch.testing.assert_close(actual_input, reference_input, atol=0, rtol=0)
            except AssertionError as error:
                rows = [dict(name=name, passed=False, error=str(error))]
                break
        if not rows:
            try:
                rows = compare_directories(root / "semantic", reference / "semantic", atol=atol, rtol=rtol,
                                           verbose=verbose, stop_on_first_failure=True, strict_dtype=True)
            except AssertionError:
                rows = json.loads((root / "semantic/comparison.json").read_text(encoding="utf-8"))
        failed = [row for row in rows if not row["passed"]]
        if failed:
            failures.append(dict(rank=rank, **failed[0]))
        _json(root / "comparison.json", rows)
        summaries.append(dict(rank=rank, checked=len(rows), failed=len(failed),
                              comparison_complete=not failed, report=str(root / "comparison.json")))
    first = min(failures, key=lambda row: (_boundary_order(row["name"]), row["rank"])) if failures else None
    report = dict(key=key, golden=str(golden), actual=str(actual), atol=atol, rtol=rtol,
                  passed=not failures, first_failure=first, ranks=summaries)
    _json(actual / "comparison.json", report)
    return report


def _latency_stats(seconds):
    values = sorted(value * 1000 for value in seconds)
    if not values:
        return dict(count=0, mean_ms=None, p50_ms=None, p95_ms=None)
    return dict(count=len(values), mean_ms=sum(values) / len(values),
                p50_ms=values[math.ceil(len(values) * 0.50) - 1],
                p95_ms=values[math.ceil(len(values) * 0.95) - 1])


def _read_external_memory(directory):
    memory_path = directory / "external_memory.json"
    try:
        external = json.loads(memory_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        external = dict(available=False, reason=f"external memory samples unavailable: {error}")
    # Older artifacts may contain full time series. New samplers retain only
    # peaks and cadence summaries, independent of workload duration.
    external.pop("samples", None)
    external.pop("first_output", None)
    return external


def _aggregate_performance(directory, size):
    external = _read_external_memory(directory)
    ranks, missing = [], []
    for rank in range(size):
        path = directory / f"rank_{rank}" / "performance.json"
        if path.is_file():
            ranks.append(json.loads(path.read_text(encoding="utf-8")))
        else:
            missing.append(rank)
    if missing:
        return dict(available=False, missing_ranks=missing, ranks=ranks, external_memory=external)
    # Use the slowest rank of each corresponding call, never an average of
    # rank-local averages. Partial runs retain only calls completed by all.
    by_rank = [{(call["step"], call["phase"]): call for call in row["calls"]} for row in ranks]
    calls = []
    for key, first in by_rank[0].items():
        if all(key in entries for entries in by_rank):
            peers = [entries[key] for entries in by_rank]
            fields = ("rows", "spec_steps", "timing_source", "kv_length", "block_table_width",
                      "accepted_tokens", "selection")
            signature = {field: first.get(field) for field in fields}
            if any(call.get(field) != signature[field] for call in peers for field in fields):
                signature = {}
            calls.append(dict(step=first["step"], phase=first["phase"],
                              elapsed_s=max(call["elapsed_s"] for call in peers),
                              cache_reused=all(call["cache_reused"] for call in peers), **signature))
    decode = [call for call in calls if call["phase"] == "decode"]
    prefill = [call for call in calls if call["phase"] == "prefill"]

    def maximum(name):
        values = [row[name] for row in ranks if row.get(name) is not None]
        return max(values) if len(values) == size else None

    return dict(
        available=True, ranks=ranks, calls=calls, external_memory=external,
        prefill_ms=prefill[0]["elapsed_s"] * 1000 if prefill else None,
        decode_first_ms=decode[0]["elapsed_s"] * 1000 if decode else None,
        decode_all=_latency_stats(call["elapsed_s"] for call in decode),
        decode_cached=_latency_stats(call["elapsed_s"] for call in decode if call["cache_reused"]),
        decode_cache_misses=sum(not call["cache_reused"] for call in decode),
        mtp_phase=_latency_stats(call["elapsed_s"] for call in calls
                                 if call["phase"] in ("mtp_prefill", "mtp_decode")),
        mtp_sequence=_latency_stats(call["elapsed_s"] for call in calls if call["phase"] == "mtp_sequence"),
        mtp_fused_extend=_latency_stats(call["elapsed_s"] for call in calls if call["phase"] == FUSED_MTP_PHASE),
        setup_s=maximum("setup_s"), precompile_s=maximum("precompile_s"),
        inference_loop_s=maximum("inference_loop_s"),
        worker_before_cleanup_s=maximum("worker_before_cleanup_s"),
        npu_peak_allocated_bytes_per_rank=maximum("npu_peak_allocated_bytes"),
        npu_peak_reserved_bytes_per_rank=maximum("npu_peak_reserved_bytes"),
        host_peak_rss_bytes_per_rank=maximum("host_peak_rss_bytes"),
    )


def _matched_performance(providers):
    """Use one sample set across providers after taking the slowest rank."""
    calls = {provider: {(call["phase"], call["step"]): call for call in report["calls"]}
             for provider, report in providers.items()}
    common = sorted(set.intersection(*(set(entries) for entries in calls.values()))) if calls else ()
    result = {}
    for phase in ("prefill", "decode", "mtp_decode", "mtp_sequence", FUSED_MTP_PHASE):
        matched = []
        for key in common:
            if key[0] != phase:
                continue
            samples = [entries[key] for entries in calls.values()]
            signatures = {(call.get("rows"), call.get("spec_steps"), call.get("timing_source"),
                           call.get("kv_length"), call.get("block_table_width"),
                           call.get("accepted_tokens"), call.get("selection"))
                          for call in samples}
            if len(signatures) != 1:
                continue
            rows, spec_steps, source, *_ = next(iter(signatures))
            if not rows or not spec_steps or source not in ("npu_event", "host_fallback"):
                continue
            if phase == "prefill" or all(call["cache_reused"] for call in samples):
                matched.append(key)
        result[phase] = dict(
            steps=[key[1] for key in matched],
            **{provider: _latency_stats(entries[key]["elapsed_s"] for key in matched)
               for provider, entries in calls.items()},
        )
    return result


def _performance_summary(run, golden, size, cached, started, status, *, fresh_golden,
                         complete, memory_run, diagnostic, memory_roots=None, memory_complete=False):
    report = dict(
        version=3, status=status, tp_size=size, golden_cached=cached,
        fresh_golden_measurement=fresh_golden,
        pipeline_total_s=time.perf_counter() - started,
        measurement=dict(
            prefill=(
                "NPU event elapsed time for the first target prefill replay after "
                "one unmeasured preparation forward"
            ),
            tpot="mean of the same decode steps with prior execution on both providers",
            decode_all="all target decode forwards, including cache misses",
            mtp="paired cached MTP calls in the selected execution mode",
            input_staging="target and split MTP include replay input updates; fused MTP stages before timing",
            npu_memory=(
                "external npu-smi process memory samples for launcher descendants; "
                "sum matching processes per device in each sample, then take maximum over samples/devices; "
                "includes native memory reported by the driver, excludes unrelated processes; "
                "sampled lower bound from the separate memory run"
            ),
            npu_allocator_memory="PyTorch allocator peak since worker device initialization; excludes native ACL/SHMEM allocations",
            host_memory="maximum rank RSS high-water mark through inference, including loading",
            total="parent wall time including setup, compilation, workers, teardown and comparison",
            timing_source="torch.npu.Event on the current stream; host wall fallback is used only if the backend has no Event",
            caveat=(
                "Prefill starts after the unmeasured cold prefill preparation; "
                "NPU event intervals can include host submission gaps"
            ),
        ),
        golden=_aggregate_performance(golden, size),
        td=_aggregate_performance(run, size),
    )

    def duration(value):
        if value is None:
            return "n/a"
        return f"{value / 1000:.2f} s" if value >= 1000 else f"{value:.2f} ms"

    def memory(value):
        return "n/a" if value is None else f"{value / 2**30:.3f}GiB"

    def ratio(td_value, golden_value, percent=False):
        if td_value is None or golden_value in (None, 0):
            return "n/a"
        value = (td_value / golden_value - 1) * 100 if percent else td_value / golden_value
        return f"{value:+.1f}%" if percent else f"{value:.2f}×"

    golden_row, td_row = report["golden"], report["td"]
    if memory_roots:
        report["memory_measurement"] = dict(
            complete=memory_complete,
            directories={name: str(path) for name, path in memory_roots.items()},
        )
        for name, directory in memory_roots.items():
            report[name]["external_memory"] = _read_external_memory(directory)
    external_golden, external_td = golden_row["external_memory"], td_row["external_memory"]
    comparable = fresh_golden and complete and not diagnostic
    memory_comparable = (
        comparable and (memory_run or (bool(memory_roots) and memory_complete))
        and external_golden["available"] and external_td["available"]
        and all(external_golden.get(field) == external_td.get(field)
                for field in ("version", "source", "interval_s", "expected_devices"))
    )
    latency_comparable = comparable and not memory_run
    report["measurement"].update(external_memory_comparable=memory_comparable,
                                 latency_comparable=latency_comparable, memory_run=memory_run,
                                 separate_memory_workers=bool(memory_roots))
    paired = {}
    if fresh_golden and not memory_run and golden_row["available"] and td_row["available"]:
        paired = _matched_performance({"golden": golden_row, "td": td_row})
        report["paired"] = paired
    _json(run / "performance.json", report)
    if golden_row["available"] and td_row["available"]:
        def latency(phase):
            row = paired.get(phase, {})
            return (row.get("golden", {}).get("mean_ms"),
                    row.get("td", {}).get("mean_ms"))

        fused_mtp = any(call["phase"] == FUSED_MTP_PHASE for call in td_row["calls"])
        mtp_metrics = (("MTP fused extend", FUSED_MTP_PHASE),) if fused_mtp else (
            ("MTP phase（decode）", "mtp_decode"), ("MTP sequence", "mtp_sequence"))
        metrics = (
            ("Prefill", *latency("prefill"), False, latency_comparable),
            ("缓存命中 TPOT", *latency("decode"), False, latency_comparable),
            *((label, *latency(phase), False, latency_comparable) for label, phase in mtp_metrics),
            ("NPU 进程显存观测峰值（下界）", external_golden.get("peak_bytes_per_device_max"),
             external_td.get("peak_bytes_per_device_max"), True, memory_comparable),
            ("PyTorch allocated 峰值", golden_row["npu_peak_allocated_bytes_per_rank"],
             td_row["npu_peak_allocated_bytes_per_rank"], True, comparable),
            ("CPU RSS 峰值", golden_row["host_peak_rss_bytes_per_rank"],
             td_row["host_peak_rss_bytes_per_rank"], True, comparable),
        )
        table_rows = [("指标", "Golden", "TD", "TD/Golden")]
        for label, golden_value, td_value, is_memory, metric_comparable in metrics:
            left = memory(golden_value) if is_memory else duration(golden_value)
            right = memory(td_value) if is_memory else duration(td_value)
            delta = ratio(td_value, golden_value, percent=is_memory) if metric_comparable else "n/a"
            table_rows.append((label, left, right, delta))

        def display_width(value):
            return sum(2 if unicodedata.east_asian_width(char) in "WFA" else 1
                       for char in str(value))

        widths = [max(display_width(row[index]) for row in table_rows)
                  for index in range(4)]
        aligns = ("left", "right", "right", "right")

        def pad(value, width, align):
            value = str(value)
            spaces = " " * max(0, width - display_width(value))
            return value + spaces if align == "left" else spaces + value

        def render(row):
            cells = [pad(value, widths[index], aligns[index])
                     for index, value in enumerate(row)]
            return "[PERF] | " + " | ".join(cells) + " |"

        print(render(table_rows[0]), flush=True)
        separators = []
        for width, align in zip(widths, aligns):
            if align == "right":
                separators.append("-" * max(2, width - 1) + ":")
            else:
                separators.append(":" + "-" * max(2, width - 1))
        print("[PERF] | " + " | ".join(separators) + " |", flush=True)
        for row in table_rows[1:]:
            print(render(row), flush=True)
    else:
        for name in ("golden", "td"):
            row = report[name]
            label = name + ("(cached measurement)" if name == "golden" and cached else "")
            if not row["available"]:
                print(f"[PERF] {label}: unavailable; missing ranks={row['missing_ranks']}", flush=True)
    if memory_roots:
        for name, external in (("Golden", external_golden), ("TD", external_td)):
            print(f"[MEMORY] {name}: available={external.get('available', False)} "
                  f"samples={external.get('sample_count', 0)} "
                  f"devices={external.get('observed_devices', 0)}/{size} "
                  f"target_interval_s={external.get('interval_s')} "
                  f"mean_gap_s={external.get('mean_sample_gap_s')} "
                  f"max_gap_s={external.get('max_sample_gap_s')} "
                  f"reason={external.get('reason', 'ok')}", flush=True)
    print(f"[PERF] pipeline_total={report['pipeline_total_s']:.3f}s report={run / 'performance.json'}", flush=True)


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
    pipeline_started = time.perf_counter()
    args = _parser().parse_args(argv)
    args.golden_root = args.golden_root.resolve()
    if args.model_path is not None:
        args.model_path = args.model_path.resolve()
        if args.random_config is not None:
            raise ValueError("--random-config cannot be combined with --model-path")
        if args.random_layer_sharing:
            raise ValueError("--random-layer-sharing cannot be combined with --model-path")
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
        generator = _random_checkpoint()
        config = generator.configuration(args.random_config, args.layers, args.full_model)
        if not args.mtp_steps:
            config["num_nextn_predict_layers"] = 0
        _validate(args, config)
        fixture_root = args.golden_root.with_name(args.golden_root.name + "-random-checkpoints")
        _check_artifact_location(fixture_root, ROOT, args.runtime_home, cann)
        print(f"[WEIGHTS] generating/verifying shared random checkpoint seed={args.seed}", flush=True)
        args.model_path = generator.generate(fixture_root, config, args.seed, share_layers=args.random_layer_sharing)
        print(f"[WEIGHTS] random checkpoint={args.model_path}", flush=True)
    else:
        print(f"[WEIGHTS] checkpoint={args.model_path}", flush=True)
    checkpoint = json.loads((args.model_path / "config.json").read_text(encoding="utf-8"))
    layers, ids, backends = _validate(args, checkpoint)
    args.op_backends = json.dumps(backends, sort_keys=True) if backends else None
    _check_artifact_location(args.golden_root, args.model_path, args.runtime_home, cann)
    print("[GOLDEN_STATE] hashing reference artifacts and checkpoint selection", flush=True)
    state = _case_state(args, checkpoint, layers, ids, cann, args.runtime_home)
    key = _digest(state)
    golden = args.golden_root / "cases" / key
    stamp = f"{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns()}"
    run = args.actual_dir.resolve() if args.actual_dir else args.golden_root / "runs" / key / stamp
    physical_tp = _physical_world_size(
        tp_size=args.tp_size, ep_size=getattr(args, "ep_size", 1),
        disable_comm=args.disable_comm)
    _check_artifact_location(
        run, args.model_path, args.runtime_home, cann, args.golden_root / "cases"
    )
    run.mkdir(parents=True, exist_ok=False)
    if args.mtp_steps:
        args.mtp_model_path = run / "mtp_checkpoint"
        _prepare_mtp_checkpoint(args.model_path, checkpoint, args.mtp_model_path)
    _json(
        run / "state.json",
        {
            "key": key,
            "conditions": state,
            "td_op_backends": args.op_backends,
        },
    )
    print(
        f"[CASE] layers={layers} TP={args.tp_size} EP={getattr(args, 'ep_size', 1)} "
        f"physical_ranks={physical_tp} "
        f"tokens={len(ids)} decode={args.decode_steps} "
        f"MTP={args.mtp_steps}\n[GOLDEN] {golden}\n[ACTUAL] {run}",
        flush=True,
    )
    hit = not args.force_golden and _valid_cache(golden, key, physical_tp)
    print(f"[GOLDEN_CACHE] {'HIT' if hit else 'MISS'}", flush=True)
    status, comparison, metrics_root = "failed", None, golden
    fresh_golden = False
    timing_args = copy.copy(args)
    timing_args.memory_sample_seconds = 0
    memory_roots, memory_complete = None, False
    try:
        pending = None
        if not hit:
            pending = args.golden_root / "cases" / (key + ".pending_" + stamp)
            metrics_root = pending
            _prepare_request(args, checkpoint, state, pending)
            _execute_workers(timing_args, "blockrt", pending, pending)
            _json(pending / "complete.json", {"format": FORMAT, "key": key, "ranks": physical_tp})
            if not _valid_cache(pending, key, physical_tp):
                raise RuntimeError("Golden worker outputs incomplete; cache will not be published")
            if golden.exists():
                golden.rename(golden.with_name(key + ".previous_" + stamp))
            pending.rename(golden)
            metrics_root = golden
            fresh_golden = True
            print(f"[GOLDEN_PUBLISHED] {golden}", flush=True)
            print(f"[LOG] {golden / 'blockrt.log'}", flush=True)
        elif args.performance and not args.generate_only:
            metrics_root = run / "golden_measurement"
            _execute_workers(timing_args, "blockrt", golden, metrics_root)
            fresh_golden = True
        if not args.generate_only:
            _execute_workers(timing_args, "td", golden, run, reference=metrics_root)
            comparison = _compare_runs(run, metrics_root, key, physical_tp, args.atol, args.rtol,
                                       verbose=args.verbose)
            if args.performance and args.memory_sample_seconds > 0:
                memory_roots = {name: run / "memory_measurement" / name for name in ("golden", "td")}
                print(f"[MEMORY] separate Golden/TD workers; target_interval_s={args.memory_sample_seconds}; "
                      "sampled timings excluded from latency comparison", flush=True)
                _execute_workers(args, "blockrt", golden, memory_roots["golden"])
                _execute_workers(args, "td", golden, memory_roots["td"], reference=memory_roots["golden"])
                memory_complete = True
            status = "allpass" if comparison["passed"] else "failed"
        else:
            status = "generated"
    except Exception:
        if pending is not None and pending.exists():
            print(f"[GOLDEN_PENDING_RETAINED] {pending}", flush=True)
            print(f"[LOG] {pending / 'blockrt.log'}", flush=True)
        raise
    finally:
        # A failed Golden worker may have only partial measurements in pending.
        if args.performance:
            try:
                diagnostic = args.scope != "final" or any(
                    os.environ.get(name, "").strip().lower() not in ("", "0", "off", "false", "no")
                    for name in ("ENABLE_PROFILE", "ENABLE_PROFILE_AICORE", "MK_DUMP_ENABLE"))
                _performance_summary(
                    run, metrics_root, physical_tp, hit, pipeline_started, status,
                    fresh_golden=fresh_golden, complete=comparison is not None,
                    memory_run=False, diagnostic=diagnostic,
                    memory_roots=memory_roots, memory_complete=memory_complete)
            except Exception as error:
                # Optional diagnostics must not replace the worker's original
                # failure or prevent the precision result from being reported.
                print(f"[PERF_SUMMARY_FAILED] {type(error).__name__}: {error}",
                      file=sys.stderr, flush=True)
    if comparison is not None:
        if comparison["passed"]:
            print(f"[ALLPASS] TP={args.tp_size} EP={getattr(args, 'ep_size', 1)} "
                  f"physical_ranks={physical_tp} "
                  f"report={run / 'comparison.json'}", flush=True)
        else:
            first = comparison["first_failure"]
            detail = {name: first[name] for name in ("first_bad_index", "max_abs_error", "dtype_match") if name in first}
            print(f"[FAIL] rank={first['rank']} boundary={first['name']} "
                  f"{json.dumps(detail)} report={run / 'comparison.json'}", flush=True)
            return 1
    return 0



def _audit_outputs(directory, outputs):
    """Validate exported outputs without changing model calls or their timers."""
    import torch

    summary, errors = {}, []
    for name, value in outputs.items():
        if not (value.is_floating_point() and name.endswith(("logits", "final_hidden"))):
            continue
        x = value.detach().cpu().float()
        finite = bool(torch.isfinite(x).all())
        nonzero = int(torch.count_nonzero(x))
        summary[name] = dict(shape=list(x.shape), finite=finite, nonzero=nonzero, numel=x.numel())
        if not finite or not nonzero:
            errors.append(name)
    _json(directory / "output-audit.json", dict(valid=not errors, errors=errors, outputs=summary))
    if errors:
        raise RuntimeError(f"invalid benchmark outputs (nonfinite or all-zero): {errors}")


def _observers():
    if __package__:
        from . import glm5_2_pipeline_observers
    else:
        import glm5_2_pipeline_observers
    return glm5_2_pipeline_observers


class PipelineAPI:
    """Version 1 of the Python workload interface used by external benchmarks.

    The pipeline owns loading, fixed replay buffers, target/MTP preparation,
    execution, timing, output persistence and teardown. Callers orchestrate
    isolated workers and analyze JSON artifacts; they never own a Session.
    Importing this API needs only the Python standard library.

    An optional observer is a context manager with
    ``target_complete(*, step, rows, builder)``. It is notified once per target
    call after device completion, outside the timer, before any subsequent
    replay. An optional mtp_fused_extend_complete hook receives the same
    arguments for fused MTP calls. Optional prepare_capture(torch, *, phase, step)
    runs before the start event. Unmeasured warm-up launches do not notify it. Observer failures
    fail the workload and still execute the pipeline's ordinary teardown.
    Native builder handles are borrowed only for the duration of the callback.
    """

    version = 1
    create_parser = staticmethod(_parser)
    validate = staticmethod(_validate)
    prepare_request = staticmethod(_prepare_request)
    prepare_mtp_checkpoint = staticmethod(_prepare_mtp_checkpoint)
    worker_environment = staticmethod(_worker_environment)
    run_logged = staticmethod(_run_logged)
    failure_details = staticmethod(_failure_details)
    aggregate_performance = staticmethod(_aggregate_performance)
    matched_performance = staticmethod(_matched_performance)
    mtp_names = staticmethod(_mtp_names)
    fused_mtp_outputs = FUSED_MTP_OUTPUTS
    runtime_state = staticmethod(_runtime_state)
    check_artifact_location = staticmethod(_check_artifact_location)
    file_hash = staticmethod(_hash)

    @staticmethod
    def validate_kv_lifecycle(directory, conditions):
        if __package__:
            from .glm52_kv_workload import validate_kv_lifecycle
        else:
            from glm52_kv_workload import validate_kv_lifecycle
        validate_kv_lifecycle(json.loads((Path(directory) / "kv-lifecycle.json").read_text()), conditions)

    @staticmethod
    def worker_command(args, kind, case, result, reference=None, *, entrypoint=None, extra_args=()):
        """Build the pipeline launcher, optionally using a client's worker entry."""
        command = _worker_command(args, kind, case, result, reference)
        if entrypoint is not None:
            command[command.index(str(Path(__file__).resolve()))] = str(Path(entrypoint).resolve())
        return command + list(extra_args)

    @staticmethod
    def operator_backends(provider):
        """Resolve the target operator catalog without importing legacy runtime_adapters."""
        if provider not in ("ascendc", "td"):
            raise ValueError("provider must be ascendc or td")
        from triton_dist.mega_kernel_ascend.models_blade.operators import SUPPORTED_OPS
        return dict.fromkeys(sorted(SUPPORTED_OPS), provider)

    @staticmethod
    def profile_observer(directory, provider, rank, ticks_per_us, *, workload=(120, 0, 0), captures=None):
        """Collect completed target Session Metrics without legacy Builder patching."""
        return _observers().ProfileObserver(
            Path(directory), provider, rank, ticks_per_us, workload,
            captures=captures, target_mode=True,
        )

    @staticmethod
    def run_worker(args, *, observer=None, audit_outputs=False, reuse_exports=False):
        """Run exactly the same worker as the pipeline CLI, using target CompiledImageCache (no legacy exports patch)."""
        del reuse_exports
        with ExitStack() as resources:
            if observer is not None:
                resources.enter_context(observer)
            _worker(args, observer=observer, audit_outputs=audit_outputs)
        return 0


def get_pipeline_api(version=1):
    """Reject incompatible clients before weight loading or NPU initialization."""
    if version != PipelineAPI.version:
        raise ValueError(f"unsupported pipeline API version {version}; available: {PipelineAPI.version}")
    return PipelineAPI()


if __name__ == "__main__":
    if hasattr(signal, "SIGTERM"):

        def terminated(*unused):
            raise KeyboardInterrupt("terminated")

        signal.signal(signal.SIGTERM, terminated)
    try:
        raise SystemExit(main())
    except Exception as error:
        if "--worker" in sys.argv or "--verbose" in sys.argv:
            raise
        print(f"[FAIL] {type(error).__name__}: {str(error).splitlines()[0]}", file=sys.stderr, flush=True)
        raise SystemExit(1)
