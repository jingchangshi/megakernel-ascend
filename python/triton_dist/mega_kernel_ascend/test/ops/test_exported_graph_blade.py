# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""One exported MK graph: add -> routing -> matmul -> matmul/RoPE -> add.

Run after sourcing the MK environment. DEVICE_ID selects the physical NPU.
The test writes build/mk-export-graph/exports.py and caller.py for inspection.
"""

import os
from pathlib import Path
import subprocess
import sys

import torch

from triton_dist.mega_kernel_ascend.models_blade.model_builder import ModelBuilder
from triton_dist.mega_kernel_ascend.models_blade.exports import load_exported_calls
from triton_dist.mega_kernel_ascend.test.ops.test_matmul_rope_blade import reference as rope_reference


COMPILER_OPTIONS = {
    "*": {"num_stages": 1},
    "add": {"num_stages": 2},
}


def main():
    os.environ["TRITON_MEGAKERNEL"] = "1"
    device_id = int(os.environ.get("DEVICE_ID", "0"))
    torch.npu.set_device(device_id)
    device = f"npu:{device_id}"
    torch.manual_seed(23)

    # 33 rows exercise the final partial tile. The mixed op consumes four
    # heads, each containing 64 matmul values and 64 RoPE values: 4 * 128 = 512.
    rows, width = 33, 512
    heads, k, n, rope = 4, 64, 128, 64

    def values(shape):
        return (torch.randint(-4, 5, shape).float() / 16).bfloat16()

    x_cpu, y_cpu = values((rows, width)), values((rows, width))
    weight_cpu = values((width, width))
    head_weight_cpu = values((heads, k, n))
    sin_cpu, cos_cpu = values((rows, rope)), values((rows, rope))
    residual_cpu = values((rows, heads, n + rope))
    row_idx_cpu = torch.randperm(rows).int().reshape(rows, 1)
    expert_idx_cpu = (torch.arange(rows, dtype=torch.int32) % 4).reshape(rows, 1)

    added = torch.empty((rows, width), dtype=torch.bfloat16, device=device)
    routed = torch.empty_like(added)
    inverse_rows = torch.empty(rows, dtype=torch.int32, device=device)
    sorted_experts = torch.empty_like(inverse_rows)
    projected = torch.empty((rows, width), dtype=torch.float32, device=device)
    mixed = torch.empty((rows, heads, n + rope), dtype=torch.bfloat16, device=device)
    output = torch.empty_like(mixed)

    builder = ModelBuilder()
    try:
        # One connected graph. Routing allocates its GM scratch through the
        # builder. Both add nodes use the same separately compiled function.
        builder.make_add(x_cpu.to(device), y_cpu.to(device), added, TILE_ROWS=16)
        builder.make_moe_init_routing(
            added, row_idx_cpu.to(device), expert_idx_cpu.to(device),
            routed, inverse_rows, sorted_experts, num_experts=4)
        builder.make_matmul_f32_bf16(
            routed, weight_cpu.T.contiguous().to(device), projected,
            BLOCK_SIZE_M=64, BLOCK_SIZE_N=128, BLOCK_SIZE_K=64,
            TILE_M=64, TILE_N=128)
        builder.make_matmul_rope(
            projected, head_weight_cpu.to(device), sin_cpu.to(device), cos_cpu.to(device),
            mixed, TILE_M=16, TILE_HEADS=2)
        # Add's row ABI takes a matrix; flatten the token and head dimensions.
        builder.make_add(
            mixed.reshape(rows * heads, n + rope),
            residual_cpu.reshape(rows * heads, n + rope).to(device),
            output.reshape(rows * heads, n + rope), TILE_ROWS=16)

        repo = Path(__file__).resolve().parents[5]
        directory = repo / "build" / "mk-export-graph"
        manifest = directory / "exports.py"
        cmake = directory / "cmake"
        artifacts = cmake / "artifacts"

        # 1. Write the graph's export declarations.
        builder.export_ops(manifest, options=COMPILER_OPTIONS)
        print(f"Manifest: {manifest}", flush=True)

        # 2. Compile every declared operator into bitcode.
        subprocess.run([
            "cmake", "-S", str(repo / "tools" / "ascend_exports"), "-B", str(cmake),
            f"-DTA_EXPORT_MANIFEST={manifest}", f"-DPython3_EXECUTABLE={sys.executable}",
        ], check=True)
        subprocess.run(["cmake", "--build", str(cmake), "--parallel", "2"], check=True)
        functions = {
            call.function
            for call in load_exported_calls(builder._op_table, artifacts).values()
        }
        assert len(functions) == 4, "Five graph nodes should share four exports"
        assert {fn.mode for fn in functions} == {"aiv", "aic", "mix"}

        # 3. Generate the MK dispatch and link the already compiled bitcode.
        source = builder.compile(export_dir=artifacts)
        caller = directory / "caller.py"
        caller.write_text(source)
        print(f"MK dispatch: {caller}", flush=True)

        # 4. Launch the same graph three times, checking every intermediate.
        added_ref = x_cpu + y_cpu
        order = expert_idx_cpu.flatten().argsort(stable=True)
        source_rows = row_idx_cpu.flatten()[order].long()
        inverse_ref = torch.empty(rows, dtype=torch.int32)
        inverse_ref[source_rows] = torch.arange(rows, dtype=torch.int32)
        routed_ref = added_ref[source_rows]
        projected_ref = routed_ref.float() @ weight_cpu.float()
        mixed_ref = rope_reference(projected_ref, head_weight_cpu, sin_cpu, cos_cpu, k, rope)
        output_ref = mixed_ref + residual_cpu

        for iteration in range(3):
            for tensor in (added, routed, projected, mixed, output):
                tensor.fill_(float("nan"))
            inverse_rows.fill_(-1)
            sorted_experts.fill_(-1)
            builder.run(device_id=device_id)
            torch.npu.synchronize()
            torch.testing.assert_close(added.cpu(), added_ref, rtol=0, atol=0)
            torch.testing.assert_close(routed.cpu(), routed_ref, rtol=0, atol=0)
            torch.testing.assert_close(inverse_rows.cpu(), inverse_ref, rtol=0, atol=0)
            torch.testing.assert_close(sorted_experts.cpu(), expert_idx_cpu.flatten()[order], rtol=0, atol=0)
            torch.testing.assert_close(projected.cpu(), projected_ref, rtol=0.02, atol=0.02)
            torch.testing.assert_close(mixed.cpu(), mixed_ref, rtol=0.02, atol=0.02)
            torch.testing.assert_close(output.cpu(), output_ref, rtol=0.02, atol=0.02)
            print(f"PASS exported graph, iteration {iteration + 1}/3", flush=True)
    finally:
        builder.finalize()


if __name__ == "__main__":
    main()
