# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Device mapping regression: physical vs ASCEND_RT_VISIBLE_DEVICES logical IDs.

Tests both Triton-distributed `driver.cpp` and external runtime `libmega.so`.
"""

import argparse
import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

from triton_dist.mega_kernel_ascend.test.compile_utils import compile_exported
from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder


def _resolve_libmega_path(explicit: Path | None = None) -> Path:
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(f"Configured libmega.so not found: {explicit}")
        return explicit
    for env_key in ("MK_LIBMEGA_PATH",):
        val = os.environ.get(env_key, "").strip()
        if val:
            p = Path(val)
            if not p.exists():
                raise FileNotFoundError(f"{env_key}={p} does not exist")
            return p
    for home_key in ("MEGAKERNEL_NPU_RUNTIME_HOME", "MEGA_KERNEL_HOME"):
        val = os.environ.get(home_key, "").strip()
        if val:
            p = Path(val) / "lib" / "libmega.so"
            if not p.exists():
                raise FileNotFoundError(f"{home_key} set to {val}, but {p} does not exist")
            return p
    found = shutil.which("aicpu_scheduler")
    if found:
        p = Path(found).resolve().parent / "lib" / "libmega.so"
        if p.exists():
            return p
    raise FileNotFoundError(
        "Unable to locate external runtime libmega.so; set MK_LIBMEGA_PATH or MEGA_KERNEL_HOME / MEGAKERNEL_NPU_RUNTIME_HOME"
    )


def _run_td_add(device_id: int) -> None:
    os.environ["TRITON_MEGAKERNEL"] = "1"
    torch.npu.set_device(device_id)
    lhs = torch.randn(128, 256, dtype=torch.bfloat16, device="npu")
    shared = torch.randn(128, 256, dtype=torch.bfloat16, device="npu")
    out = torch.empty(128, 256, dtype=torch.bfloat16, device="npu")

    builder = ModelBuilder()
    builder.make_shared_for_add(lhs, shared, out)
    compile_exported(builder)
    try:
        builder.run(device_id=device_id)
        torch.npu.synchronize()
        torch.testing.assert_close(out, lhs + shared, atol=0, rtol=0)
    finally:
        builder.finalize()
    print(
        f"[PASS] TD ModelBuilder add succeeded on user device_id={device_id} "
        f"(ASCEND_RT_VISIBLE_DEVICES={os.environ.get('ASCEND_RT_VISIBLE_DEVICES', '<unset>')!r})",
        flush=True,
    )


def _run_libmega_probe(user_dev_id: int, expected_logic_dev: int, libmega_path: Path) -> None:
    torch.npu.set_device(user_dev_id)
    # Force ACL runtime init on this device
    _ = torch.empty((4,), dtype=torch.float32, device="npu")
    libacl = ctypes.CDLL("libascendcl.so", mode=ctypes.RTLD_GLOBAL)
    logic_dev = ctypes.c_int32(-1)
    rc = libacl.aclrtGetLogicDevIdByUserDevId(ctypes.c_int32(user_dev_id), ctypes.byref(logic_dev))
    assert rc == 0 and logic_dev.value == expected_logic_dev, (
        f"aclrtGetLogicDevIdByUserDevId({user_dev_id}) returned rc={rc}, "
        f"logic_dev={logic_dev.value}, expected={expected_logic_dev}"
    )

    # Verify external runtime libmega.so loads cleanly and exposes public C launch ABI + mapping import
    libmega = ctypes.CDLL(str(libmega_path), mode=ctypes.RTLD_LOCAL)
    assert hasattr(libmega, "aclrtLaunchMega"), f"Missing public symbol aclrtLaunchMega in {libmega_path}"
    assert hasattr(libmega, "aclrtLaunchMegaWithGraphId"), (
        f"Missing public symbol aclrtLaunchMegaWithGraphId in {libmega_path}"
    )

    nm_undef = subprocess.run(
        ["nm", "-D", "--undefined-only", str(libmega_path)],
        capture_output=True, text=True, check=True,
    )
    assert any(
        sym in nm_undef.stdout
        for sym in ("rtGetVisibleDeviceIdByLogicDeviceId", "aclrtGetLogicDevIdByUserDevId")
    ), f"External {libmega_path} does not dynamically import a device-id mapping helper"

    hal = ctypes.CDLL(None)
    assert hasattr(hal, "halResMap"), "halResMap symbol missing from loaded Ascend HAL"
    print(
        f"[PASS] external libmega.so + aclrtGetLogicDevIdByUserDevId(user_dev={user_dev_id}) -> "
        f"logic_dev={logic_dev.value} (expected={expected_logic_dev}, "
        f"ASCEND_RT_VISIBLE_DEVICES={os.environ.get('ASCEND_RT_VISIBLE_DEVICES', '<unset>')!r})",
        flush=True,
    )


def _spawn(mode: str, device_id: int, expected_logic_dev: int, visible: str | None, libmega: Path | None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    if visible is None:
        env.pop("ASCEND_RT_VISIBLE_DEVICES", None)
    else:
        env["ASCEND_RT_VISIBLE_DEVICES"] = visible
    cmd = [
        sys.executable,
        __file__,
        "--child-mode",
        mode,
        "--device",
        str(device_id),
        "--expected-logic-dev",
        str(expected_logic_dev),
    ]
    if libmega is not None:
        cmd.extend(["--libmega", str(libmega)])
    return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--child-mode", choices=("td", "libmega"), default=None)
    parser.add_argument("--device", type=int, default=None)
    parser.add_argument(
        "--physical-device",
        type=int,
        default=int(os.environ.get("MEGAKERNEL_NPU_DEVICE_ID") or os.environ.get("DEVICE_ID") or "0"),
    )
    parser.add_argument("--expected-logic-dev", type=int, default=None)
    parser.add_argument("--libmega", type=Path, default=None)
    args = parser.parse_args()

    dev = args.physical_device if args.device is None else args.device
    if args.child_mode == "td":
        _run_td_add(dev)
        return
    if args.child_mode == "libmega":
        libmega_path = _resolve_libmega_path(args.libmega)
        expected = dev if args.expected_logic_dev is None else args.expected_logic_dev
        _run_libmega_probe(dev, expected, libmega_path)
        return

    phys = dev
    libmega_path = _resolve_libmega_path(args.libmega)

    # 1) Unset ASCEND_RT_VISIBLE_DEVICES -> explicit physical device
    r_unset_td = _spawn("td", phys, phys, None, libmega_path)
    print(f"[unset/td dev={phys} rc={r_unset_td.returncode}]\n{r_unset_td.stdout}{r_unset_td.stderr}", flush=True)
    assert r_unset_td.returncode == 0, f"unset/td dev={phys} failed: {r_unset_td.stderr}"

    r_unset_ext = _spawn("libmega", phys, phys, None, libmega_path)
    print(f"[unset/libmega dev={phys} rc={r_unset_ext.returncode}]\n{r_unset_ext.stdout}{r_unset_ext.stderr}", flush=True)
    assert r_unset_ext.returncode == 0, f"unset/libmega dev={phys} failed: {r_unset_ext.stderr}"

    # 2) ASCEND_RT_VISIBLE_DEVICES=<phys> -> logical user device 0 maps to physical <phys>
    r_vis_ext = _spawn("libmega", 0, phys, str(phys), libmega_path)
    print(f"[vis={phys}/libmega dev=0 rc={r_vis_ext.returncode}]\n{r_vis_ext.stdout}{r_vis_ext.stderr}", flush=True)
    assert r_vis_ext.returncode == 0, f"vis={phys}/libmega dev=0 failed: {r_vis_ext.stderr}"

    r_vis_td = _spawn("td", 0, phys, str(phys), libmega_path)
    print(f"[vis={phys}/td dev=0 rc={r_vis_td.returncode}]\n{r_vis_td.stdout}{r_vis_td.stderr}", flush=True)
    assert r_vis_td.returncode == 0, f"vis={phys}/td dev=0 failed: {r_vis_td.stderr}"
    print(
        f"[PASS] test_device_mapping_blade: both unset(dev={phys}) and ASCEND_RT_VISIBLE_DEVICES={phys}(dev=0) passed",
        flush=True,
    )


if __name__ == "__main__":
    main()
