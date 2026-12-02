# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
#
# Pure IR conversion tests; no NPU hardware or SHMEM runtime is required.

import pytest

from test_gm_addr_args_indices import _make_context, _parse, _run_pass


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize(
    "core_type", ["cube", "vector", "cube_and_vector", "cube_or_vector"]
)
def test_extern_core_type_preserved(core_type, mixed):
    """Preserve explicit placement and defer flexible placement to NPU-IR."""
    dot = ""
    if mixed:
        dot = """
        %lhs = arith.constant dense<0.0> : tensor<1x1xbf16>
        %rhs = arith.constant dense<0.0> : tensor<1x1xbf16>
        %acc = arith.constant dense<0.0> : tensor<1x1xf32>
        %dot = tt.dot %lhs, %rhs, %acc, inputPrecision = tf32 : tensor<1x1xbf16> * tensor<1x1xbf16> -> tensor<1x1xf32>
        """
    ctx = _make_context()
    module = _parse(
        ctx,
        f"""
        module {{
          tt.func public @kernel() attributes {{noinline = false}} {{
            {dot}
            "distributed.extern_call"() {{libname = "custom_device", libpath = "", pure = false, symbol = "custom_operation", distributed.core_type = "{core_type}"}} : () -> ()
            tt.return
          }}
        }}
        """,
    )
    _run_pass(module, ctx)
    out = module.str()
    assert "distributed.extern_call" not in out
    assert f"hivm.tcore_type = #hivm.tcore_type<{core_type.upper()}>" in out
    assert "distributed.core_type" not in out


@pytest.mark.parametrize("mixed", [False, True])
def test_distributed_core_type_deferred(mixed):
    """Built-in distributed operations also retain their flexible core type."""
    dot = ""
    if mixed:
        dot = """
        %lhs = arith.constant dense<0.0> : tensor<1x1xbf16>
        %rhs = arith.constant dense<0.0> : tensor<1x1xbf16>
        %acc = arith.constant dense<0.0> : tensor<1x1xf32>
        %dot = tt.dot %lhs, %rhs, %acc, inputPrecision = tf32 : tensor<1x1xbf16> * tensor<1x1xbf16> -> tensor<1x1xf32>
        """
    ctx = _make_context()
    module = _parse(
        ctx,
        f"""
        module {{
          tt.func public @kernel(%out: !tt.ptr<i32>, %mesh: i32) attributes {{noinline = false}} {{
            {dot}
            %rank = distributed.get_rank %mesh : i32
            tt.store %out, %rank : !tt.ptr<i32>
            tt.return
          }}
        }}
        """,
    )
    _run_pass(module, ctx)
    out = module.str()
    assert "distributed.get_rank" not in out
    assert 'symbol = "aclshmem_my_pe"' in out
    assert "hivm.tcore_type = #hivm.tcore_type<CUBE_OR_VECTOR>" in out


@pytest.mark.parametrize("runtime_team", [False, True])
@pytest.mark.parametrize("symbol", ["aclshmem_team_my_pe", "custom_team_rank"])
def test_subteam_membership_query_deferred(symbol, runtime_team):
    """Keep the membership query flexible while preserving its predicate."""
    team_arg = "%team: i32" if runtime_team else ""
    team_value = "" if runtime_team else "%team = arith.constant 1 : i32"
    ctx = _make_context()
    module = _parse(
        ctx,
        f"""
        module {{
          tt.func public @kernel({team_arg}) attributes {{noinline = false}} {{
            {team_value}
            %zero = arith.constant 0 : i32
            %rank = "distributed.extern_call"(%team) {{libname = "custom_device", libpath = "", pure = true, symbol = "{symbol}", distributed.core_type = "cube_or_vector"}} : (i32) -> i32
            %member = arith.cmpi sge, %rank, %zero : i32
            scf.if %member {{
              "distributed.extern_call"(%team) {{libname = "custom_device", libpath = "", pure = false, symbol = "aclshmem_barrier", distributed.core_type = "cube_and_vector"}} : (i32) -> ()
            }}
            tt.return
          }}
        }}
        """,
    )
    _run_pass(module, ctx)
    out = module.str()
    query = next(line for line in out.splitlines() if f'symbol = "{symbol}"' in line)
    assert "hivm.tcore_type = #hivm.tcore_type<CUBE_OR_VECTOR>" in query
    assert "-> i32" in query
    assert "arith.cmpi sge" in out
    assert "scf.if" in out
    assert 'symbol = "aclshmem_barrier"' in out
    assert "hivm.tcore_type = #hivm.tcore_type<CUBE_AND_VECTOR>" in out
    assert "distributed.extern_call" not in out
