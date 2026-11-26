# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Bound memory regression scripts without requiring a custom CI command."""
import os
from pathlib import Path
import signal
import subprocess
import sys

_WORKER = "--memory-test-worker"


def run_command(command, timeout):
    """Return the child status; kill its compiler/worker group on interruption."""
    with subprocess.Popen(command, start_new_session=True) as process:
        def terminate(signum, _frame):
            raise SystemExit(128 + signum)

        previous = signal.signal(signal.SIGTERM, terminate)
        try:
            try:
                status = process.wait(timeout=timeout)
                return status if status >= 0 else 128 - status
            except subprocess.TimeoutExpired:
                print(f"[FAIL] memory test exceeded {timeout}s: {command[0]}",
                      file=sys.stderr, flush=True)
                return 124
        finally:
            # Also handles KeyboardInterrupt/SystemExit. Kill the whole group,
            # including descendants left behind by a failed compiler parent.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            signal.signal(signal.SIGTERM, previous)


def run_with_timeout(filename, timeout):
    """Call from __main__ before toolchain imports; preserve all user arguments."""
    if sys.argv[1:2] == [_WORKER]:
        del sys.argv[1]
        return
    command = [sys.executable, "-u", str(Path(filename).resolve()), _WORKER, *sys.argv[1:]]
    raise SystemExit(run_command(command, timeout))
