# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Licensed under the MIT License.

import re

import pytest

from triton_dist.language.extra import libshmem_device
from triton_dist.language.extra.ascend import libaclshmem_device

from test_gm_addr_args_indices import _make_context, _parse, _run_pass


UDMA_PIPE_S_EXTERN_IR = r"""
module {
  tt.func public @kernel(%bf16_dst: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
                         %bf16_src: !tt.ptr<bf16> {tt.divisibility = 16 : i32},
                         %i8_dst: !tt.ptr<i8> {tt.divisibility = 16 : i32},
                         %i8_src: !tt.ptr<i8> {tt.divisibility = 16 : i32},
                         %sig_addr: !tt.ptr<i64> {tt.divisibility = 16 : i32},
                         %num_elements: i32,
                         %signal: i64,
                         %pe: i32) attributes {noinline = false} {
    %lhs = arith.constant dense<0.000000e+00> : tensor<1x1xbf16>
    %rhs = arith.constant dense<0.000000e+00> : tensor<1x1xbf16>
    %acc = arith.constant dense<0.000000e+00> : tensor<1x1xf32>
    %dot = tt.dot %lhs, %rhs, %acc, inputPrecision = tf32 : tensor<1x1xbf16> * tensor<1x1xbf16> -> tensor<1x1xf32>
    "distributed.extern_call"(%bf16_dst, %bf16_src, %num_elements, %pe) {distributed.core_type = "vector", libname = "libshmem_device", libpath = "", pure = false, symbol = "aclshmemi_udma_put_nbi_bfloat16"} : (!tt.ptr<bf16>, !tt.ptr<bf16>, i32, i32) -> ()
    "distributed.extern_call"(%bf16_dst, %bf16_src, %num_elements, %sig_addr, %signal, %pe) {distributed.core_type = "vector", libname = "libshmem_device", libpath = "", pure = false, symbol = "aclshmemx_udma_put_signal_nbi_bfloat16"} : (!tt.ptr<bf16>, !tt.ptr<bf16>, i32, !tt.ptr<i64>, i64, i32) -> ()
    "distributed.extern_call"(%i8_dst, %i8_src, %num_elements, %pe) {distributed.core_type = "vector", libname = "libshmem_device", libpath = "", pure = false, symbol = "aclshmemi_udma_put_nbi_int8"} : (!tt.ptr<i8>, !tt.ptr<i8>, i32, i32) -> ()
    "distributed.extern_call"(%i8_dst, %i8_src, %num_elements, %sig_addr, %signal, %pe) {distributed.core_type = "vector", libname = "libshmem_device", libpath = "", pure = false, symbol = "aclshmemx_udma_put_signal_nbi_int8"} : (!tt.ptr<i8>, !tt.ptr<i8>, i32, !tt.ptr<i64>, i64, i32) -> ()
    "distributed.extern_call"(%pe) {distributed.core_type = "vector", libname = "libshmem_device", libpath = "", pure = false, symbol = "aclshmemx_udma_quiet"} : (i32) -> ()
    tt.return
  }
}
"""


def _extract_udma_custom_ops(module_str):
    custom_ops = {}
    for line in module_str.splitlines():
        if "hir.custom" not in line or "udma" not in line:
            continue
        symbol = re.search(r'symbol = "([^"]+)"', line).group(1)
        indices = re.search(r"gm_addr_args_indices = array<i32([^>]*)>", line)
        body = indices.group(1).lstrip(":").strip()
        custom_ops[symbol] = {
            "line": line,
            "gm_indices": (
                [int(index.strip()) for index in body.split(",")] if body else []
            ),
        }
    return custom_ops


def _expected_put_type_map():
    return {
        (
            libaclshmem_device.core.pointer_type(
                libaclshmem_device.core.dtype(core_dtype)
            ),
            libaclshmem_device.core.pointer_type(
                libaclshmem_device.core.dtype(core_dtype)
            ),
            libaclshmem_device.tl.uint32,
            libaclshmem_device.tl.int32,
        ): (
            "aclshmemi_udma_put_nbi_"
            + libaclshmem_device.DTYPE_TO_KERNEL_SUFFIX[core_dtype],
            (),
        )
        for core_dtype in libaclshmem_device.RMA_DTYPES
    }


def _expected_put_signal_type_map():
    return {
        (
            libaclshmem_device.core.pointer_type(
                libaclshmem_device.core.dtype(core_dtype)
            ),
            libaclshmem_device.core.pointer_type(
                libaclshmem_device.core.dtype(core_dtype)
            ),
            libaclshmem_device.tl.uint32,
            libaclshmem_device.pi_u64_t,
            libaclshmem_device.tl.uint64,
            libaclshmem_device.tl.int32,
        ): (
            "aclshmemx_udma_put_signal_nbi_"
            + libaclshmem_device.DTYPE_TO_KERNEL_SUFFIX[core_dtype],
            (),
        )
        for core_dtype in libaclshmem_device.RMA_DTYPES
    }


@pytest.mark.ci
@pytest.mark.dist
def test_udma_pipe_s_python_extern_abi(monkeypatch):
    semantic = object()
    calls = []
    core_types = []

    def fake_cast(value, dtype, _semantic=None):
        assert _semantic is semantic
        return ("cast", value, dtype)

    def fake_extern_call(
        lib_name,
        lib_path,
        args,
        type_map,
        is_pure,
        _semantic=None,
    ):
        assert _semantic is semantic
        calls.append(
            {
                "lib_name": lib_name,
                "lib_path": lib_path,
                "args": args,
                "type_map": type_map,
                "is_pure": is_pure,
            }
        )
        return "extern_result"

    def fake_mark_core_type(call, core_type, _semantic=None):
        assert _semantic is semantic
        core_types.append((call, core_type))
        return call

    monkeypatch.setattr(libaclshmem_device.tl, "cast", fake_cast)
    monkeypatch.setattr(libaclshmem_device, "extern_call", fake_extern_call)
    monkeypatch.setattr(libaclshmem_device, "_mark_core_type", fake_mark_core_type)

    dest = object()
    source = object()
    num_elements = object()
    sig_addr = object()
    signal = object()
    pe = object()

    put_result = libaclshmem_device.udma_put_nbi(
        dest,
        source,
        num_elements,
        pe,
        _semantic=semantic,
    )
    signal_result = libaclshmem_device.udma_put_signal_nbi(
        dest,
        source,
        num_elements,
        sig_addr,
        signal,
        pe,
        _semantic=semantic,
    )
    quiet_result = libaclshmem_device.udma_quiet(pe, _semantic=semantic)

    assert put_result == "extern_result"
    assert signal_result == "extern_result"
    assert quiet_result == "extern_result"
    assert core_types == [("extern_result", "vector")] * 3

    assert calls[0] == {
        "lib_name": "libshmem_device",
        "lib_path": "",
        "args": [
            dest,
            source,
            ("cast", num_elements, libaclshmem_device.tl.uint32),
            ("cast", pe, libaclshmem_device.tl.int32),
        ],
        "type_map": _expected_put_type_map(),
        "is_pure": False,
    }
    assert calls[1] == {
        "lib_name": "libshmem_device",
        "lib_path": "",
        "args": [
            dest,
            source,
            ("cast", num_elements, libaclshmem_device.tl.uint32),
            sig_addr,
            ("cast", signal, libaclshmem_device.tl.uint64),
            ("cast", pe, libaclshmem_device.tl.int32),
        ],
        "type_map": _expected_put_signal_type_map(),
        "is_pure": False,
    }
    assert calls[2] == {
        "lib_name": "libshmem_device",
        "lib_path": "",
        "args": [("cast", pe, libaclshmem_device.tl.int32)],
        "type_map": {
            (libaclshmem_device.tl.int32,): ("aclshmemx_udma_quiet", ())
        },
        "is_pure": False,
    }


@pytest.mark.ci
@pytest.mark.dist
def test_udma_pipe_s_public_dispatches_are_exposed():
    assert callable(libshmem_device.udma_put_nbi)
    assert callable(libshmem_device.udma_put_signal_nbi)
    assert callable(libshmem_device.udma_quiet)
    assert not hasattr(libshmem_device, "udma_bfloat16_put_nbi")
    assert not hasattr(libshmem_device, "udma_bfloat16_put_signal_nbi")
    assert not hasattr(libaclshmem_device, "udma_bfloat16_put_nbi")
    assert not hasattr(libaclshmem_device, "udma_bfloat16_put_signal_nbi")


@pytest.mark.ci
@pytest.mark.dist
def test_udma_pipe_s_extern_calls_convert_to_vector_custom_ops():
    ctx = _make_context()
    module = _parse(ctx, UDMA_PIPE_S_EXTERN_IR)
    _run_pass(module, ctx)

    custom_ops = _extract_udma_custom_ops(module.str())
    expected_symbols = {
        "aclshmemi_udma_put_nbi_bfloat16",
        "aclshmemx_udma_put_signal_nbi_bfloat16",
        "aclshmemi_udma_put_nbi_int8",
        "aclshmemx_udma_put_signal_nbi_int8",
        "aclshmemx_udma_quiet",
    }
    assert set(custom_ops) == expected_symbols

    for op in custom_ops.values():
        assert "hivm.tcore_type = #hivm.tcore_type<VECTOR>" in op["line"]
        assert "hivm.pipe = #hivm.pipe<PIPE_S>" in op["line"]
        assert "pure = false" in op["line"]
        assert "no_side_effect" not in op["line"]

    for symbol in (
        "aclshmemi_udma_put_nbi_bfloat16",
        "aclshmemi_udma_put_nbi_int8",
    ):
        assert custom_ops[symbol]["gm_indices"] == [0, 1]
    for symbol in (
        "aclshmemx_udma_put_signal_nbi_bfloat16",
        "aclshmemx_udma_put_signal_nbi_int8",
    ):
        assert custom_ops[symbol]["gm_indices"] == [0, 1, 3]
    assert custom_ops["aclshmemx_udma_quiet"]["gm_indices"] == []
