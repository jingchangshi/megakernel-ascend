# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Licensed under the MIT License.
#
# This test validates that DMA operations (barrier, put/get, signal operations)
# are assigned the correct core types after conversion to hivm.custom.
# Verifies explicit dispatch annotations are preserved by lowering.
# Pure IR-level test, does not require NPU hardware.
#
# Note: conftest.py in this directory imports torch at the top level. In environments
# without NPU driver installed, set TORCH_DEVICE_BACKEND_AUTOLOAD=0 before running.
# This test itself does not depend on torch or NPU driver.

import os
import re
import tempfile

import pytest
from triton._C import libtriton
from triton_dist.language.extra.ascend.aclshmem_constants import (
    ACLSHMEMAtomicOp, ACLSHMEMSignalOp, ACLSHMEMTransport,
)


def _make_context():
    """Construct an MLIRContext with all relevant dialects loaded."""
    ir = libtriton.ir
    distributed = libtriton.distributed
    ascend = libtriton.ascend
    ctx = ir.context()
    disable_multithreading = getattr(ctx, "disable_multithreading", None)
    if disable_multithreading is not None:
        disable_multithreading()
    ir.load_dialects(ctx)
    distributed.ir.load_dialects(ctx)
    ascend.ir.load_dialects(ctx)
    ascend.load_dialects(ctx)
    return ctx


def _parse(ctx, ir_str):
    """Construct IR from string, write to temp file and parse as module."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".mlir", delete=False) as f:
        f.write(ir_str)
        path = f.name
    try:
        return libtriton.ir.parse_mlir_module(path, ctx)
    finally:
        os.unlink(path)


def _run_pass(module, ctx):
    """Run the distributed -> hivm conversion pass on the module."""
    pm = libtriton.ir.pass_manager(ctx)
    libtriton.distributed.ascend_passes.ttgpuir.add_convert_triton_distributed_to_hivm(
        pm
    )
    previous = os.environ.get("MLIR_DISABLE_MULTITHREADING")
    os.environ["MLIR_DISABLE_MULTITHREADING"] = "1"
    try:
        pm.run(module, "")
    finally:
        if previous is None:
            os.environ.pop("MLIR_DISABLE_MULTITHREADING", None)
        else:
            os.environ["MLIR_DISABLE_MULTITHREADING"] = previous


def _extract_core_types(module_str):
    """Extract symbol and core_type from each hivm.hir.custom operator in printed IR.

    Returns [(symbol, core_type_str), ...] in order of appearance.
    core_type_str can be "VECTOR", "CUBE_AND_VECTOR", or None if attribute is missing.
    The pass emits: hivm.tcore_type = #hivm.tcore_type<CUBE_AND_VECTOR>
    """
    results = []
    for line in module_str.splitlines():
        if "hivm.hir.custom" not in line:
            continue
        sym_match = re.search(r'symbol = "([^"]+)"', line)
        core_match = re.search(r"hivm\.tcore_type = #hivm\.tcore_type<(\w+)>", line)
        symbol = sym_match.group(1) if sym_match else "?"
        core_type = core_match.group(1) if core_match else None
        results.append((symbol, core_type))
    return results


# IR containing barrier_all operation, which should be assigned CUBE_AND_VECTOR core type
BARRIER_ALL_IR = r"""
module {
  tt.func public @kernel(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<1xf32>
    distributed.extern_call {distributed.core_type = "cube_and_vector", libname = "", libpath = "", symbol = "aclshmem_barrier_all", pure = false} : () -> ()
    %p0 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>>
    tt.store %p0, %cst : tensor<1x!tt.ptr<f32>>
    tt.return
  }
}
"""


@pytest.mark.ci
@pytest.mark.dist
def test_barrier_all_core_type():
    """Verify aclshmem_barrier_all is assigned CUBE_AND_VECTOR core type."""
    ctx = _make_context()
    module = _parse(ctx, BARRIER_ALL_IR)
    _run_pass(module, ctx)
    out = module.str()

    core_types = _extract_core_types(out)
    assert core_types, "No hivm.custom operators found after conversion"
    by_symbol = {sym: ctype for sym, ctype in core_types}

    assert (
        "aclshmem_barrier_all" in by_symbol
    ), f"aclshmem_barrier_all not found in converted IR: {by_symbol}"
    assert by_symbol["aclshmem_barrier_all"] == "CUBE_AND_VECTOR", (
        f"aclshmem_barrier_all should have CUBE_AND_VECTOR core type, "
        f"actual: {by_symbol['aclshmem_barrier_all']}"
    )


# IR containing vector-only barrier operation
BARRIER_VEC_IR = r"""
module {
  tt.func public @kernel(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32}) attributes {noinline = false} {
    %cst = arith.constant dense<0.000000e+00> : tensor<1xf32>
    distributed.extern_call {distributed.core_type = "vector", libname = "", libpath = "", symbol = "aclshmemx_barrier_all_vec", pure = false} : () -> ()
    %p0 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>>
    tt.store %p0, %cst : tensor<1x!tt.ptr<f32>>
    tt.return
  }
}
"""


@pytest.mark.ci
@pytest.mark.dist
def test_barrier_vec_core_type():
    """Verify aclshmemx_barrier_all_vec is assigned VECTOR core type."""
    ctx = _make_context()
    module = _parse(ctx, BARRIER_VEC_IR)
    _run_pass(module, ctx)
    out = module.str()

    core_types = _extract_core_types(out)
    assert core_types, "No hivm.custom operators found after conversion"
    by_symbol = {sym: ctype for sym, ctype in core_types}

    assert (
        "aclshmemx_barrier_all_vec" in by_symbol
    ), f"aclshmemx_barrier_all_vec not found in converted IR: {by_symbol}"
    assert by_symbol["aclshmemx_barrier_all_vec"] == "VECTOR", (
        f"aclshmemx_barrier_all_vec should have VECTOR core type, "
        f"actual: {by_symbol['aclshmemx_barrier_all_vec']}"
    )


# IR containing put/get memory operations (both blocking and non-blocking)
# All should be assigned VECTOR core type
RMA_OPS_IR = r"""
module {
  tt.func public @kernel(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                         %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                         %arg2: i32) attributes {noinline = false} {
    %c64 = arith.constant 64 : i64
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<1xf32>
    distributed.extern_call %arg0, %arg1, %c64, %c0_i32 {distributed.core_type = "vector", libname = "", libpath = "", symbol = "aclshmem_putmem_float", pure = false} : (!tt.ptr<f32>, !tt.ptr<f32>, i64, i32) -> ()
    distributed.extern_call %arg0, %arg1, %c64, %c0_i32 {distributed.core_type = "vector", libname = "", libpath = "", symbol = "aclshmem_getmem_float", pure = false} : (!tt.ptr<f32>, !tt.ptr<f32>, i64, i32) -> ()
    distributed.extern_call %arg0, %arg1, %c64, %c0_i32 {distributed.core_type = "vector", libname = "", libpath = "", symbol = "aclshmem_putmem_nbi_float", pure = false} : (!tt.ptr<f32>, !tt.ptr<f32>, i64, i32) -> ()
    distributed.extern_call %arg0, %arg1, %c64, %c0_i32 {distributed.core_type = "vector", libname = "", libpath = "", symbol = "aclshmem_getmem_nbi_float", pure = false} : (!tt.ptr<f32>, !tt.ptr<f32>, i64, i32) -> ()
    %p0 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>>
    tt.store %p0, %cst : tensor<1x!tt.ptr<f32>>
    tt.return
  }
}
"""


@pytest.mark.ci
@pytest.mark.dist
def test_rma_ops_core_types():
    """Verify put/get memory operations are assigned VECTOR core type."""
    ctx = _make_context()
    module = _parse(ctx, RMA_OPS_IR)
    _run_pass(module, ctx)
    out = module.str()

    core_types = _extract_core_types(out)
    assert core_types, "No hivm.custom operators found after conversion"
    by_symbol = {sym: ctype for sym, ctype in core_types}

    # All RMA operations should have VECTOR core type
    rma_ops = [
        "aclshmem_putmem_float",
        "aclshmem_getmem_float",
        "aclshmem_putmem_nbi_float",
        "aclshmem_getmem_nbi_float",
    ]
    for op in rma_ops:
        assert op in by_symbol, f"{op} not found in converted IR: {by_symbol}"
        assert (
            by_symbol[op] == "VECTOR"
        ), f"{op} should have VECTOR core type, actual: {by_symbol[op]}"


# IR containing signal operations (both blocking and non-blocking)
# All should be assigned VECTOR core type
SIGNAL_OPS_IR = r"""
module {
  tt.func public @kernel(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                         %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                         %arg2: !tt.ptr<i64> {tt.divisibility = 16 : i32},
                         %arg3: i32) attributes {noinline = false} {
    %c64 = arith.constant 64 : i64
    %c1_i64 = arith.constant 1 : i64
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<1xf32>
    distributed.extern_call %arg0, %arg1, %c64, %arg2, %c1_i64, %c0_i32 {distributed.core_type = "vector", libname = "", libpath = "", symbol = "aclshmem_putmem_signal_float", pure = false} : (!tt.ptr<f32>, !tt.ptr<f32>, i64, !tt.ptr<i64>, i64, i32) -> ()
    distributed.extern_call %arg0, %arg1, %c64, %arg2, %c1_i64, %c0_i32 {distributed.core_type = "vector", libname = "", libpath = "", symbol = "aclshmem_putmem_signal_nbi_float", pure = false} : (!tt.ptr<f32>, !tt.ptr<f32>, i64, !tt.ptr<i64>, i64, i32) -> ()
    %p0 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>>
    tt.store %p0, %cst : tensor<1x!tt.ptr<f32>>
    tt.return
  }
}
"""


@pytest.mark.ci
@pytest.mark.dist
def test_signal_ops_core_types():
    """Verify signal operations are assigned VECTOR core type."""
    ctx = _make_context()
    module = _parse(ctx, SIGNAL_OPS_IR)
    _run_pass(module, ctx)
    out = module.str()

    core_types = _extract_core_types(out)
    assert core_types, "No hivm.custom operators found after conversion"
    by_symbol = {sym: ctype for sym, ctype in core_types}

    # All signal operations should have VECTOR core type
    signal_ops = [
        "aclshmem_putmem_signal_float",
        "aclshmem_putmem_signal_nbi_float",
    ]
    for op in signal_ops:
        assert op in by_symbol, f"{op} not found in converted IR: {by_symbol}"
        assert (
            by_symbol[op] == "VECTOR"
        ), f"{op} should have VECTOR core type, actual: {by_symbol[op]}"


# IR containing multiple DMA operations with different core types in one kernel
MIXED_OPS_IR = r"""
module {
  tt.func public @kernel(%arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                         %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32},
                         %arg2: i32) attributes {noinline = false} {
    %c64 = arith.constant 64 : i64
    %c0_i32 = arith.constant 0 : i32
    %cst = arith.constant dense<0.000000e+00> : tensor<1xf32>
    distributed.extern_call {distributed.core_type = "cube_and_vector", libname = "", libpath = "", symbol = "aclshmem_barrier_all", pure = false} : () -> ()
    distributed.extern_call %arg0, %arg1, %c64, %c0_i32 {distributed.core_type = "vector", libname = "", libpath = "", symbol = "aclshmem_putmem_float", pure = false} : (!tt.ptr<f32>, !tt.ptr<f32>, i64, i32) -> ()
    distributed.extern_call {distributed.core_type = "vector", libname = "", libpath = "", symbol = "aclshmemx_barrier_all_vec", pure = false} : () -> ()
    distributed.extern_call %arg0, %arg1, %c64, %c0_i32 {distributed.core_type = "vector", libname = "", libpath = "", symbol = "aclshmem_getmem_nbi_float", pure = false} : (!tt.ptr<f32>, !tt.ptr<f32>, i64, i32) -> ()
    %p0 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1x!tt.ptr<f32>>
    tt.store %p0, %cst : tensor<1x!tt.ptr<f32>>
    tt.return
  }
}
"""


@pytest.mark.ci
@pytest.mark.dist
def test_mixed_ops_core_types():
    """Verify mixed DMA operations each get their correct core type."""
    ctx = _make_context()
    module = _parse(ctx, MIXED_OPS_IR)
    _run_pass(module, ctx)
    out = module.str()

    core_types = _extract_core_types(out)
    assert core_types, "No hivm.custom operators found after conversion"
    by_symbol = {sym: ctype for sym, ctype in core_types}

    # Verify each operation has its expected core type
    expected_types = {
        "aclshmem_barrier_all": "CUBE_AND_VECTOR",
        "aclshmem_putmem_float": "VECTOR",
        "aclshmemx_barrier_all_vec": "VECTOR",
        "aclshmem_getmem_nbi_float": "VECTOR",
    }
    for op, expected in expected_types.items():
        assert op in by_symbol, f"{op} not found in converted IR: {by_symbol}"
        assert (
            by_symbol[op] == expected
        ), f"{op} should have {expected} core type, actual: {by_symbol[op]}"


@pytest.mark.parametrize(
    "core_type", ["cube", "vector", "cube_and_vector", "cube_or_vector"]
)
@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("symbol", ["user_custom", "aclshmem_barrier_all"])
def test_explicit_core_type_is_authoritative(core_type, symbol, mixed):
    # Even a formerly hard-coded SHMEM symbol must follow its annotation.
    text = BARRIER_ALL_IR.replace("aclshmem_barrier_all", symbol).replace(
        'distributed.core_type = "cube_and_vector"',
        f'distributed.core_type = "{core_type}"',
    )
    text = _with_dot(text) if mixed else text
    ctx = _make_context()
    module = _parse(ctx, text)
    _run_pass(module, ctx)
    assert _extract_core_types(module.str()) == [(symbol, core_type.upper())]


@pytest.mark.parametrize(
    "annotation",
    ["", 'distributed.core_type = "invalid", ', "distributed.core_type = 1 : i32, "],
)
def test_invalid_extern_core_type(annotation):
    text = BARRIER_ALL_IR.replace(
        'distributed.core_type = "cube_and_vector", ', annotation
    )
    ctx = _make_context()
    module = _parse(ctx, text)
    with pytest.raises(RuntimeError):
        _run_pass(module, ctx)


@pytest.mark.parametrize(
    "name,args,expected",
    [
        ("my_pe", [], "cube_or_vector"),
        ("n_pes", [], "cube_or_vector"),
        ("team_my_pe", [0], "cube_or_vector"),
        ("team_n_pes", [0], "cube_or_vector"),
        ("team_translate_pe", [0, 0, 0], "cube_or_vector"),
        ("team_pe_mapping", [0, 0], "cube_or_vector"),
        ("int_p", ["ptr", 1, 0], "cube_or_vector"),
        ("remote_ptr", ["ptr", 0], "cube_or_vector"),
        ("signal_op", ["ptr", 1, 0, 0], "cube_or_vector"),
        ("signal_wait_until", ["ptr", 0, 1], "cube_or_vector"),
        ("quiet", [], "cube_or_vector"),
        ("fence", [], "cube_or_vector"),
        ("barrier_all", [], "cube_and_vector"),
        ("barrier", [0], "cube_and_vector"),
        ("sync", [0], "cube_and_vector"),
        ("sync_all", [], "cube_and_vector"),
        ("barrier_all_vec", [], "vector"),
        ("barrier_vec", [0], "vector"),
        ("sync_vec", [0], "vector"),
        ("sync_vec_all", [], "vector"),
        ("g", ["ptr", 0], "cube_or_vector"),
        ("atomic_op", ["ptr", 1, 0, ACLSHMEMAtomicOp.ADD], "vector"),
        ("atomic_fetch_op", ["ptr", 1, 0, ACLSHMEMAtomicOp.ADD], "vector"),
        ("getmem", ["ptr", "src", 4, 0], "vector"),
        ("putmem", ["ptr", "src", 4, 0], "vector"),
        ("getmem_nbi", ["ptr", "src", 4, 0], "vector"),
        ("putmem_nbi", ["ptr", "src", 4, 0], "vector"),
        ("putmem_signal", ["ptr", "src", 4, "ptr", 1, 0, 0], "vector"),
        ("putmem_signal_nbi", ["ptr", "src", 4, "ptr", 1, 0, 0], "vector"),
        ("putmem_nbi_lowlevel", ["ptr", "src", 1, 0], "vector"),
        ("putmem_signal_nbi_lowlevel", ["ptr", "src", 1, "sig", 1, ACLSHMEMSignalOp.SET, 0], "vector"),
        ("quiet_lowlevel", [0], "vector"),
    ],
)
def test_shmem_dispatch_emits_core_type(name, args, expected, ascend950_atomic_target):
    import triton.language as tl
    from triton.language.semantic import TritonSemantic
    from triton_dist.language.extra.ascend import libaclshmem_device

    ctx = _make_context()
    module = _parse(
        ctx,
        "module { tt.func private @dispatch(!tt.ptr<i32>, !tt.ptr<i32>, !tt.ptr<i64>) }",
    )
    func = module.get_function("dispatch")
    builder = libtriton.distributed.ir.DistributedOpBuilder(ctx)
    builder.set_insertion_point_to_start(func.add_entry_block())
    semantic = TritonSemantic(builder)
    pointers = {
        "ptr": tl.tensor(func.args(0), tl.pointer_type(tl.int32)),
        "src": tl.tensor(func.args(1), tl.pointer_type(tl.int32)),
        "sig": tl.tensor(func.args(2), tl.pointer_type(tl.uint64)),
    }
    values = [pointers[arg] if isinstance(arg, str) else arg for arg in args]
    kwargs = {"transport": ACLSHMEMTransport.UDMA} if name.endswith("_lowlevel") else {}
    getattr(libaclshmem_device, name)(*values, **kwargs, _semantic=semantic)
    builder.ret([])
    calls = [
        line for line in module.str().splitlines() if "distributed.extern_call" in line
    ]
    assert len(calls) == 1
    assert f'distributed.core_type = "{expected}"' in calls[0]


def _with_dot(text):
    dot = """
    %lhs = arith.constant dense<0.0> : tensor<1x1xbf16>
    %acc = arith.constant dense<0.0> : tensor<1x1xf32>
    %dot = tt.dot %lhs, %lhs, %acc, inputPrecision = tf32 : tensor<1x1xbf16> * tensor<1x1xbf16> -> tensor<1x1xf32>
    """
    return text.replace("    tt.return", dot + "    tt.return")


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("fixture", ["GET_RANK_IR", "WAIT_CONSUME_IR"])
def test_native_distributed_op_core_types(fixture, mixed):
    import test_gm_addr_args_indices as fixtures

    text = getattr(fixtures, fixture)
    ctx = _make_context()
    module = _parse(ctx, _with_dot(text) if mixed else text)
    _run_pass(module, ctx)
    core_types = _extract_core_types(module.str())
    assert core_types
    for symbol, core_type in core_types:
        # WAIT_CONSUME_IR contains one int32 ADD, which requires Vector.
        expected = "VECTOR" if symbol == "aclshmemx_signal_op" else "CUBE_OR_VECTOR"
        assert core_type == expected, symbol


@pytest.mark.parametrize("ratio", ["0:1", "1:0", "1:1", "1:2"])
@pytest.mark.parametrize("mixed", [False, True])
def test_core_ratio_validation_preserved(ratio, mixed):
    text = BARRIER_ALL_IR.replace(
        "module {", f'module attributes {{distributed.core_ratio = "{ratio}"}} {{'
    )
    ctx = _make_context()
    module = _parse(ctx, _with_dot(text) if mixed else text)
    if ratio == "0:1" and mixed:
        with pytest.raises(RuntimeError):
            _run_pass(module, ctx)
    else:
        _run_pass(module, ctx)
        assert "hivm.core_ratio" in module.str()
        assert _extract_core_types(module.str()) == [
            ("aclshmem_barrier_all", "CUBE_AND_VECTOR")
        ]
