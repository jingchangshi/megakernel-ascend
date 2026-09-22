"""Host-side checks for the phase-one packed runtime-args ABI.

These tests intentionally do not initialize an NPU.  Device execution remains
covered by the existing operator smoke tests on the test machine.
"""

import struct
from types import SimpleNamespace

from triton_dist.mega_kernel_ascend.models_blade.model_builder import (
    ModelBuilder,
    TILING_BYTES_PER_OP,
)
from triton_dist.mega_kernel_ascend.models_blade.driver import MegaKernelLauncher


def _assert_raises(exception_type, message, callback):
    try:
        callback()
    except exception_type as exc:
        assert message in str(exc), (
            f"expected {message!r} in {exception_type.__name__}: {exc}")
        return
    raise AssertionError(f"expected {exception_type.__name__} containing {message!r}")


def _builder_with(*payloads):
    builder = ModelBuilder.__new__(ModelBuilder)
    builder._op_table = {i: object() for i in range(len(payloads))}
    builder._tiling = {
        i: SimpleNamespace(packed_args=payload)
        for i, payload in enumerate(payloads)
    }
    return builder


def test_runtime_slots_are_dense_and_zero_padded():
    packed = _builder_with(struct.pack("<3i", 4, 8, 2), b"\x01\x02")._pack_tiling_data()
    assert len(packed) == 2 * TILING_BYTES_PER_OP
    assert packed[:12] == struct.pack("<3i", 4, 8, 2)
    assert packed[12:TILING_BYTES_PER_OP] == b"\0" * (TILING_BYTES_PER_OP - 12)
    assert packed[TILING_BYTES_PER_OP:TILING_BYTES_PER_OP + 2] == b"\x01\x02"


def test_runtime_slot_rejects_oversized_payload():
    _assert_raises(
        ValueError,
        "slot capacity",
        lambda: _builder_with(
            b"x" * (TILING_BYTES_PER_OP + 1))._pack_tiling_data(),
    )


def test_runtime_slot_rejects_sparse_op_ids():
    builder = _builder_with(b"x")
    builder._tiling = {1: builder._tiling[0]}
    _assert_raises(ValueError, "exactly one slot", builder._pack_tiling_data)


def test_runtime_slot_rejects_missing_tail_op():
    builder = _builder_with(b"x")
    builder._op_table[1] = object()
    _assert_raises(ValueError, "exactly one slot", builder._pack_tiling_data)


def test_launcher_forwards_tilegraph_and_packed_args():
    captured = []
    launcher = MegaKernelLauncher.__new__(MegaKernelLauncher)
    launcher.launch = lambda *args: captured.append(args)
    payload = b"runtime-args"
    launcher(0, 24, 1, "kernel.o", "op.bin", "callback.so",
             kernel_type=2, tilegraph_path="tile.bin", tiling_data=payload)
    assert captured == [(
        0, 24, 1, "kernel.o", "op.bin", "tile.bin", "callback.so", 2, payload, []
    )]


def main():
    tests = (
        test_runtime_slots_are_dense_and_zero_padded,
        test_runtime_slot_rejects_oversized_payload,
        test_runtime_slot_rejects_sparse_op_ids,
        test_runtime_slot_rejects_missing_tail_op,
        test_launcher_forwards_tilegraph_and_packed_args,
    )
    for test in tests:
        test()
        print(f"[PASS] {test.__name__}")


if __name__ == "__main__":
    main()
