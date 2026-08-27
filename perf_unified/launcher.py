# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Single-node launcher for declarative Ascend operator benchmarks."""

from __future__ import annotations

import argparse
import importlib.util
import os
import shlex
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, MutableMapping, Optional, Sequence, Tuple


_PORT_CONFLICT_MARKERS = (
    "address already in use",
    "eaddrinuse",
    "bind failed",
    "failed to bind",
    "port is already in use",
)


@dataclass(frozen=True)
class LaunchConfig:
    command: Tuple[str, ...]
    environment: Mapping[str, str]
    master_port: int
    shmem_port: int
    physical_devices: Tuple[str, ...]


def find_free_port() -> int:
    """Ask the OS for an unused loopback TCP port."""

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as handle:
        handle.bind(("127.0.0.1", 0))
        return int(handle.getsockname()[1])


def _visible_devices(environment: Mapping[str, str], num_cards: int) -> Tuple[str, ...]:
    raw = environment.get("ASCEND_RT_VISIBLE_DEVICES", "")
    devices = tuple(value.strip() for value in raw.split(",") if value.strip())
    if not devices:
        return tuple(str(device_id) for device_id in range(num_cards))
    if len(devices) < num_cards:
        raise ValueError(
            f"--num-cards={num_cards}, but ASCEND_RT_VISIBLE_DEVICES only "
            f"contains {len(devices)} device(s): {raw!r}"
        )
    selected = devices[:num_cards]
    if len(set(selected)) != len(selected):
        raise ValueError(
            "ASCEND_RT_VISIBLE_DEVICES contains duplicate selected device IDs: "
            f"{','.join(selected)}"
        )
    return selected


def build_launch_config(
    operator_file: str,
    output_path: str,
    num_cards: int,
    *,
    correctness_only: bool = False,
    environment: Optional[Mapping[str, str]] = None,
    python_executable: Optional[str] = None,
    port_factory: Callable[[], int] = find_free_port,
) -> LaunchConfig:
    if num_cards <= 0:
        raise ValueError("--num-cards must be positive")
    operator = Path(operator_file).expanduser().resolve()
    if not operator.is_file():
        raise FileNotFoundError(f"operator file does not exist: {operator}")
    output = Path(output_path).expanduser().resolve()
    source_environment: Mapping[str, str] = os.environ if environment is None else environment
    child_environment: MutableMapping[str, str] = dict(source_environment)
    devices = _visible_devices(source_environment, num_cards)
    child_environment["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(devices)

    master_port = int(port_factory())
    shmem_port = int(port_factory())
    while shmem_port == master_port:
        shmem_port = int(port_factory())
    child_environment["MASTER_ADDR"] = "127.0.0.1"
    child_environment["MASTER_PORT"] = str(master_port)
    child_environment["G_IP_PORT"] = f"tcp://127.0.0.1:{shmem_port}"
    if not child_environment.get("HCCL_NPU_SOCKET_PORT_RANGE", "").strip():
        child_environment["HCCL_NPU_SOCKET_PORT_RANGE"] = "auto"

    runner = Path(__file__).resolve().with_name("runner.py")
    executable = python_executable or sys.executable
    command = (
        executable,
        "-m",
        "torch.distributed.run",
        "--nnodes=1",
        f"--nproc-per-node={num_cards}",
        "--max-restarts=0",
        "--master-addr=127.0.0.1",
        f"--master-port={master_port}",
        str(runner),
        str(operator),
        "--output",
        str(output),
        "--expected-world-size",
        str(num_cards),
    )
    if correctness_only:
        command += ("--correctness-only",)
    return LaunchConfig(
        command=command,
        environment=dict(child_environment),
        master_port=master_port,
        shmem_port=shmem_port,
        physical_devices=devices,
    )


def run_child(config: LaunchConfig) -> Tuple[int, bool]:
    """Stream worker output and identify explicit TCP bind conflicts."""

    process = subprocess.Popen(
        config.command,
        env=dict(config.environment),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    port_conflict = False
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
        lowered = line.lower()
        port_conflict = port_conflict or any(
            marker in lowered for marker in _PORT_CONFLICT_MARKERS
        )
    return int(process.wait()), port_conflict


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Launch declarative Ascend correctness and Torch Event tests"
    )
    parser.add_argument("operator_file")
    parser.add_argument("--num-cards", type=int, default=1)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--correctness-only",
        action="store_true",
        help="run correctness cases without Torch Event performance measurements",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if importlib.util.find_spec("torch") is None:
        parser.error(
            "the current Python environment does not provide torch; activate the "
            "Ascend test environment before running the launcher"
        )
    return_code = 1
    for attempt in range(2):
        try:
            config = build_launch_config(
                args.operator_file,
                args.output,
                args.num_cards,
                correctness_only=args.correctness_only,
            )
        except (FileNotFoundError, ValueError) as error:
            parser.error(str(error))
        print(
            f"[INFO] cards={','.join(config.physical_devices)} "
            f"master_port={config.master_port} shmem_port={config.shmem_port}",
            flush=True,
        )
        print(f"[INFO] launch: {shlex.join(config.command)}", flush=True)
        return_code, port_conflict = run_child(config)
        if return_code == 0:
            break
        if not port_conflict or attempt == 1:
            return return_code
        print("[WARNING] port conflict detected; retrying with new ports", flush=True)
    if return_code != 0:
        return return_code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
