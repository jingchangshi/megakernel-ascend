# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host tests for ``models_blade.compiler``'s dispatch compile lock and JIT helper
cache keys.

These cover only code paths in ``models_blade.compiler`` itself (the
cross-process ``flock``, the process-local dispatch artifact cache/dedup, and
a JIT helper's own ``cache_key``). None of it depends on
``decentralized_runner``, unlike the decentralized-kernel cache-key tests in
``test_dispatch_cache_determinism.py``, so a fix scoped to the compiler's
locking can be run and submitted on its own.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from triton_dist.mega_kernel_ascend.models_blade.compiler import (
    clear_dispatch_artifact_cache,
    compile_dispatch,
    cross_process_compile_lock,
    dispatch_artifact_key,
)


class TestDispatchArtifactKey(unittest.TestCase):
    def test_dispatch_artifact_key_changes_when_library_content_changes(self):
        class _FakeLib:
            def __init__(self, content_hash: str):
                self.symbol = "op_sym"
                self.mode = "aiv"
                self.content_hash = content_hash

        k1 = dispatch_artifact_key("src", "target", {"a": 1}, libraries=(_FakeLib("aaa"),))
        k2 = dispatch_artifact_key("src", "target", {"a": 1}, libraries=(_FakeLib("aaa"),))
        k3 = dispatch_artifact_key("src", "target", {"a": 1}, libraries=(_FakeLib("bbb"),))
        self.assertEqual(k1, k2)
        self.assertNotEqual(k1, k3)


class TestHelperCacheKey(unittest.TestCase):
    def test_helper_cache_key_independent_of_warmup_order(self):
        probe = r"""
import json, sys
from triton_dist.mega_kernel_ascend.kernels import dynamic_quant_v2 as dq

mode = sys.argv[1]
if mode == "prehash_helper":
    _ = dq._dynamic_quant_v2_fp8_row.cache_key
print(json.dumps({"compute_key": dq.dynamic_quant_v2_compute.cache_key}))
"""
        keys = []
        for mode in ("cold", "prehash_helper"):
            proc = subprocess.run(
                [sys.executable, "-c", probe, mode],
                env=os.environ.copy(),
                capture_output=True,
                text=True,
                check=True,
            )
            line = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")][-1]
            keys.append(json.loads(line)["compute_key"])
        self.assertEqual(keys[0], keys[1])


class TestCrossProcessCompileLock(unittest.TestCase):
    def test_cross_process_compile_lock_serializes_and_releases_on_error(self):
        worker_script = r"""
import os, sys, time
from pathlib import Path
from triton_dist.mega_kernel_ascend.models_blade.compiler import cross_process_compile_lock

events_path = Path(sys.argv[1])
worker_id = sys.argv[2]
fail_mode = sys.argv[3] == "fail"
with cross_process_compile_lock("unit-test-shared-artifact"):
    with events_path.open("a", encoding="utf-8") as fh:
        fh.write(f"enter:{worker_id}\n")
    time.sleep(0.08)
    with events_path.open("a", encoding="utf-8") as fh:
        fh.write(f"exit:{worker_id}\n")
    if fail_mode:
        raise RuntimeError("boom")
"""
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "cache"
            events_path = Path(tmp) / "events.log"
            env = os.environ.copy()
            env["TRITON_CACHE_DIR"] = str(cache_dir)

            p1 = subprocess.Popen(
                [sys.executable, "-c", worker_script, str(events_path), "w1", "fail"],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            p2 = subprocess.Popen(
                [sys.executable, "-c", worker_script, str(events_path), "w2", "ok"],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            rc1 = p1.wait(timeout=15)
            rc2 = p2.wait(timeout=15)
            self.assertNotEqual(rc1, 0)
            self.assertEqual(rc2, 0)
            lines = events_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 4)
            # Strict mutual exclusion: whichever worker entered first must exit before the other enters.
            first = lines[0].split(":")[1]
            second = lines[2].split(":")[1]
            self.assertNotEqual(first, second)
            self.assertEqual(lines, [f"enter:{first}", f"exit:{first}", f"enter:{second}", f"exit:{second}"])

    def test_cross_process_compile_lock_raises_with_path_when_cache_root_unwritable(self):
        # A path component that is a plain file makes the lock directory
        # uncreatable without relying on permission bits that root may ignore.
        # The lock must raise with the offending path, not fall back silently.
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            blocker = Path(tmp) / "blocker"
            blocker.write_text("not a directory")
            bad_cache_dir = blocker / "cache"
            with patch(
                "triton_dist.mega_kernel_ascend.models_blade.compiler._canonical_triton_cache_dir",
                return_value=bad_cache_dir,
            ):
                with self.assertRaises(OSError) as ctx:
                    with cross_process_compile_lock("probe-key"):
                        pass
            self.assertIn(str(bad_cache_dir / ".td_compile_locks"), str(ctx.exception))


class TestCompileDispatchLocking(unittest.TestCase):
    def setUp(self):
        clear_dispatch_artifact_cache()

    def tearDown(self):
        clear_dispatch_artifact_cache()

    def test_compile_dispatch_dedups_identical_key_across_threads(self):
        """Concurrent callers with the identical dispatch identity must compile once."""
        compile_calls = []
        compile_calls_lock = threading.Lock()

        def compile_fn():
            with compile_calls_lock:
                compile_calls.append(1)
            time.sleep(0.05)
            return "same-artifact"

        results = []
        results_lock = threading.Lock()

        def worker():
            compiled, reused = compile_dispatch("same-src", "target", {}, compile_fn)
            with results_lock:
                results.append((compiled, reused))

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)
        self.assertFalse(any(t.is_alive() for t in threads))

        self.assertEqual(len(compile_calls), 1, "compile_fn ran more than once for an identical dispatch key")
        self.assertEqual(len(results), 4)
        self.assertTrue(all(compiled == "same-artifact" for compiled, _ in results))
        reused_flags = sorted(reused for _, reused in results)
        self.assertEqual(reused_flags, [False, True, True, True])

    def test_compile_dispatch_hot_cache_not_blocked_by_concurrent_cold_compile(self):
        """A cache hit for key B must not wait on key A's in-flight cold compile.

        Regresses holding the process-local cache lock across the
        cross-process wait: that would serialize every unrelated cache hit
        in the process behind whichever compile currently holds the
        cross-process lock.
        """
        # Warm a cache entry for an unrelated key up front.
        compiled, reused = compile_dispatch("fast-src", "target", {}, lambda: "fast-artifact")
        self.assertFalse(reused)
        self.assertEqual(compiled, "fast-artifact")

        slow_started = threading.Event()
        release_slow = threading.Event()

        def slow_compile():
            slow_started.set()
            if not release_slow.wait(timeout=5):
                raise AssertionError("test setup: release_slow was never set")
            return "slow-artifact"

        slow_result = {}

        def run_slow():
            slow_result["value"], slow_result["reused"] = compile_dispatch("slow-src", "target", {}, slow_compile)

        slow_thread = threading.Thread(target=run_slow)
        slow_thread.start()
        try:
            self.assertTrue(slow_started.wait(timeout=5), "slow compile_fn never started")

            start = time.monotonic()
            again_compiled, again_reused = compile_dispatch(
                "fast-src", "target", {}, lambda: self.fail("must not recompile an already-cached key"))
            elapsed = time.monotonic() - start

            self.assertTrue(again_reused)
            self.assertEqual(again_compiled, "fast-artifact")
            self.assertLess(
                elapsed, 1.0,
                "cache hit for an unrelated key waited on another key's in-flight cold compile -- "
                "the process-local cache lock must not be held across the cross-process wait")
        finally:
            release_slow.set()
            slow_thread.join(timeout=5)

        self.assertFalse(slow_thread.is_alive())
        self.assertEqual(slow_result.get("value"), "slow-artifact")
        self.assertFalse(slow_result.get("reused"))


if __name__ == "__main__":
    unittest.main()
