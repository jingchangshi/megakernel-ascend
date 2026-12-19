# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Host tests for deterministic dispatch cache keys and cross-process compile locking."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from triton_dist.mega_kernel_ascend.models_blade.compiler import (
    cross_process_compile_lock,
    dispatch_artifact_key,
)
from triton_dist.mega_kernel_ascend.models_blade.decentralized_runner import (
    OpSpec,
    _load_kernel_module,
    generate_decentralized_kernel_src,
)


class TestDispatchCacheDeterminism(unittest.TestCase):
    def test_decentralized_kernel_module_uses_deterministic_module_name(self):
        ops = (
            OpSpec(op_id=0, name="op_0_add", core_mode="aiv", ascendc_symbol="dtile_ascendc_add"),
            OpSpec(
                op_id=1,
                name="op_1_rope",
                core_mode="mix",
                ascendc_symbol="dtile_ascendc_matmul_rope",
            ),
        )
        src = generate_decentralized_kernel_src(ops, launch_mode="mix", emit_mix_sync=True)
        with _load_kernel_module(src, ()) as mod_a, _load_kernel_module(src, ()) as mod_b:
            self.assertEqual(mod_a.__name__, "_td_decentralized_worker_kernel")
            self.assertEqual(mod_b.__name__, "_td_decentralized_worker_kernel")
            self.assertEqual(mod_a._mix_entry_sync.__module__, "_td_decentralized_worker_kernel")
            self.assertEqual(mod_b._mix_entry_sync.__module__, "_td_decentralized_worker_kernel")
            self.assertEqual(mod_a._mix_exit_sync.__module__, "_td_decentralized_worker_kernel")
            self.assertEqual(mod_b._mix_exit_sync.__module__, "_td_decentralized_worker_kernel")
            self.assertEqual(
                mod_a.decentralized_worker_kernel.cache_key,
                mod_b.decentralized_worker_kernel.cache_key,
            )

    def test_complete_backend_cache_key_matches_across_processes_and_hash_seeds(self):
        probe = r"""
import hashlib, json, os
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler.compiler import get_cache_invalidating_env_vars, get_cache_key, make_backend
from triton.runtime.driver import driver
from triton_dist.mega_kernel_ascend.models_blade.compiler import (
    MEGA_BACKEND,
    ensure_mega_backend_registered,
)
from triton_dist.mega_kernel_ascend.models_blade.decentralized_runner import (
    OpSpec,
    _load_kernel_module,
    generate_decentralized_kernel_src,
)

class _HostTargetDriver:
    def get_current_target(self):
        return GPUTarget("npu", "Ascend950DT", 0)

try:
    _arch = driver.active.get_current_target().arch
except Exception:
    driver.set_active(_HostTargetDriver())
    _arch = "Ascend950DT"

ensure_mega_backend_registered()
ops = (
    OpSpec(op_id=0, name="op_0_add", core_mode="aiv", ascendc_symbol="dtile_ascendc_add"),
    OpSpec(op_id=1, name="op_1_rope", core_mode="mix", ascendc_symbol="dtile_ascendc_matmul_rope"),
)
src = generate_decentralized_kernel_src(ops, launch_mode="mix", emit_mix_sync=True)
sig = {
    "worker_queue_offsets_ptr": "*i32",
    "worker_queue_counts_ptr": "*i32",
    "task_table_ptr": "*i64",
    "dep_slots_ptr": "*i32",
    "completion_ptr": "*i32",
    "completion_addr": "i64",
    "task_table_addr": "i64",
    "expected_gen": "i32",
}
consts = {"SLOT_STRIDE": 16, "USE_DCCI": True, "ENABLE_TASK_PRELOAD": True}
target = GPUTarget(MEGA_BACKEND, _arch, 0)
backend = make_backend(target)
options = backend.parse_options({
    "disable_auto_inject_block_sync": True,
    "enable_auto_bind_sub_block": False,
    "multibuffer": True,
})
env_vars = get_cache_invalidating_env_vars()
with _load_kernel_module(src, ()) as mod:
    ast_src = ASTSource(fn=mod.decentralized_worker_kernel, signature=sig, constexprs=consts)
    base_key = get_cache_key(ast_src, backend, options, env_vars=env_vars)
    module_ir, deps, dep_digest = backend.prepare_device_libraries(ast_src, options)
    full_hash = hashlib.sha256((base_key + dep_digest).encode("utf-8")).hexdigest()
    ir_text = module_ir.str_nodebug()
print(json.dumps({
    "full_hash": full_hash,
    "dep_digest": dep_digest,
    "has_fixed_sync_symbol": "@_td_decentralized_worker_kernel._mix_entry_sync" in ir_text,
    "dep_count": len(deps),
}))
"""
        results = []
        for seed in ("11", "97"):
            env = os.environ.copy()
            env["PYTHONHASHSEED"] = seed
            proc = subprocess.run(
                [sys.executable, "-c", probe],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, f"probe failed (seed={seed}):\n{proc.stderr}\n{proc.stdout}")
            line = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")][-1]
            results.append(json.loads(line))
        self.assertTrue(results[0]["has_fixed_sync_symbol"])
        self.assertGreater(results[0]["dep_count"], 0)
        self.assertEqual(results[0]["dep_digest"], results[1]["dep_digest"])
        self.assertEqual(results[0]["full_hash"], results[1]["full_hash"])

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


if __name__ == "__main__":
    unittest.main()
