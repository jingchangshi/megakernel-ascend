# MegaKernel Ascend Target Compiler & Runtime Architecture

> Single-source machine-readable DSM policy: `python/triton_dist/mega_kernel_ascend/models_blade/target/dsm_policy.py`.
> Mechanical gates: `test/host/test_target_s1_contracts.py` .. `test_target_s6_audit_and_backends.py` and `dev_tools/check_agent_harness.py`.

## 1. End-to-End Compilation & Execution Pipeline

Models on the target chain compile and lower through one explicit, acyclic pipeline with zero compatibility facades or reverse callbacks:

```text
L4 Model (hand-written GraphIR via ir.GraphBuilder; e.g. glm5_2/target_program, mtp_program, target_runtime, rankmixer)
  -> L2 ir.verify / ir.specialize / ir.rewrite
  -> L2 planning.JointPlanner.compile(Program, CompileRequest)
       |-- L1-A operators.resolve_region / emit_artifact + tiling plugins (VariantSolution, TaskCost, DeviceArtifact)
       |-- L2   planning.derive_dependencies + planning.plan_memory (5-pool GM/SHMEM + required_order + view slot_roots)
       |-- L1-B scheduling.plan_schedule (static_queue with 3-role MIX physical projection | aicpu) + control_encoder (MKDC | MKAC)
       `-> ExecutionPlan + LaunchSpec
  -> L3 serving.Session (prepare / freeze / run / rebind / close; pre-derived weights owned by L4)
       `-> L1-B runtime.CompiledImageCache + runtime.generate_backend_kernel_source
                + runtime.lower_launch_spec (DecentralizedDeviceTables | AicpuDeviceTables)
                + runtime.DeviceBackendExecutor + runtime.RuntimeInstance
```

## 2. Strict Lower-Triangular DSM Layering

Allowed import edges are enforced mechanically by AST ratchets against `target/dsm_policy.py`:

| Layer | Package | Allowed Direct Dependencies | Hard Invariants |
| :--- | :--- | :--- | :--- |
| **L0** | `models_blade/target` | Standard library only | Read-only `TargetSpec`, wire-aligned `DType`/`Layout`/`MemoryPool`, DSM policy. Zero device probing or env reads. |
| **L1-A** | `models_blade/operators`, `models_blade/tiling` | `target` | Authoritative L1-A tiling plugins and capability catalog (`resolve_region`, `emit_artifact`), `TaskCost`, exact kernel ABI (`packed_args`, `constexprs`, `workspaces`, `alias_input_indices`). Zero imports of `ir`, `planning`, `scheduling`, `runtime`, `serving`, `models`, or `os.environ`. |
| **L1-B** | `models_blade/scheduling`, `models_blade/runtime` | `target` (`runtime` -> `scheduling`) | Backend-owned schedulers (`static_queue` with physical 3-role MIX projection & acyclicity check, `aicpu`), binary control encoding (`MKDC`/`MKAC`), explicit-symbol resident-worker/AICPU `@triton_dist.jit` linker (zero `import *`), cross-process `flock` image cache, `lower_launch_spec` (`DecentralizedDeviceTables` / `AicpuDeviceTables`), `DeviceBackendExecutor`, and `RuntimeInstance` binding/view-derivation/async-owner/process-quarantine lifecycle. Zero imports of `operators`, `tiling`, `ir`, `planning`, `serving`, or `models`. |
| **L2** | `models_blade/ir`, `models_blade/planning` | `ir` -> `target`; `planning` -> `target`, `ir`, `operators`, `scheduling` | `ir` enforces graph-owned `Value` identity and strided view bounds (zero Pass or operator imports). `planning.JointPlanner` is the sole candidate orchestrator, owning tile dependency derivation (RAW/WAR/WAW + view root-coordinate projection), 5-pool GM/SHMEM reuse with maximal-frontier `required_order` edges and `slot_roots`, and `ExecutionPlan` freezing. |
| **L3** | `models_blade/serving` | `target`, `ir`, `planning`, `runtime` | Model-agnostic `Session` (`register_program`, `prepare`, `freeze`, `run`, `close`), `make_device_executor`, and `make_image_cache`. Consumes pre-derived weights without calling back into L4 models. Zero LLM assumptions. |
| **L4** | `models_blade/models/<arch>` | `target`, `ir`, `planning`, `serving` | Isolated model pods (`glm5_2` target/MTP/runtime modules, `rankmixer`). Zero cross-model imports, zero L1-A/L1-B imports, zero legacy builder imports, zero hardware queries. |

Legacy builder/provider/engine files remain outside `dsm_policy.TARGET_SUBPACKAGES` and are strictly forbidden from being imported by any L0–L4 target module.

## 3. Core Engineering Invariants

1. **GM Materialization, Views & Safe Reuse**: All surviving cross-op tensor edges are GM-materialized. Zero-copy reshapes, slices, and dtype reinterpretations are `ViewSpec` values whose derived slots auto-resolve to `root_ptr + byte_offset` on every bind and rebind; physical reorders are explicit `OpNode`s. Recyclable GM reuse computes the maximal DAG frontier over all unfinished writers and final readers so partial-read reuse can never overwrite live tiles.
2. **Value-Only Pillar Communication**: Only L2 owns compilation iteration. L1-A returns `VariantSolution | UnsupportedRegion` and `TaskCost` by value (`AIV=(1,1)`, `AIC=(2,2)`, `MIX=(6 if moe_affinity else 4, 4)`). L1-B returns `ScheduleDraft | ScheduleConflict` by value. Lower layers never invoke callbacks into higher layers.
3. **Zero Default Diagnostic Overhead**: `GraphBuilder.record()` taps are metadata-only and never pin `PERSISTENT_GM` slots during default memory planning.
4. **Honest Capability Reporting & Strict Binding**: Unsupported operators, missing native AscendC host tilers, missing required numeric attributes, illegal external buffer overlaps, and missing weight bindings fail loudly with structured errors. Freeze-mode hot paths reject uncached compilations with `DispatchNotPreparedError`; in-flight async launches retain storage owners across `rebind()` and `close()`, and uncertain async failures quarantine `RuntimeInstance` and retain owners at process scope.
5. **Zero Import-Time Device Probing**: Importing `triton_dist` (preserving callable `triton_dist.jit` under every import order), `mega_kernel_ascend`, `models_blade`, or any target subpackage on a CPU-only host with `TORCH_DEVICE_BACKEND_AUTOLOAD=0 ASCEND_RT_VISIBLE_DEVICES=` must never touch NPU drivers or `torch_npu`.

## 4. Verification Gates

Host-only pure-CPU verification (must pass without NPU):

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 ASCEND_RT_VISIBLE_DEVICES= \
  python3 -m unittest discover -s python/triton_dist/mega_kernel_ascend/test/host -p "test_target_s*.py" -v
python3 python/triton_dist/mega_kernel_ascend/dev_tools/check_agent_harness.py --strict-diff --receipt
```

Device-side NPU verification (requires active NPU hardware and native build):

```bash
make -f python/triton_dist/mega_kernel_ascend/test/Makefile ci
```
