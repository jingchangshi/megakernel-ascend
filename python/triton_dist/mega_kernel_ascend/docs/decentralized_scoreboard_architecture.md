# Decentralized Scoreboard Megakernel Architecture on Ascend NPU

This document specifies the design of the Ascend NPU execution backend for the decentralized scoreboard route under [`mega_triton_kernel`](../../mega_triton_kernel/).

---

## 1. Overall MIX Architecture & Core-Affine Scheduling

On Ascend NPU, `ModelBuilder(device="npu")` executes a single persistent MIX kernel (`MEGA_TRITON_KERNEL`) organized around independent **AIC (Cube)** and **AIV (Vector)** execution queues:

1. **Core-Type Partitioning (`scheduler.resolve_core_type` & `enque_tasks_ascend`)**:
   - Matrix/Cube operators (`MLPFC1Task`, `MLPFC2Task`, `LinearTask`, `QKVProjTask`, `OProjTask`) are assigned to AIC workers (`0 .. num_active_blocks - 1`).
   - Vector/Elementwise operators (`SiLUMulUpTask`, `AddTask`) are assigned to AIV sub-core workers (`block_id * num_sub_vectors + sub_id`, typically `2 * num_active_blocks` workers).
   - Tasks are distributed round-robin per queue family without mutating upstream backend-agnostic task classes (MRO-based core resolution with explicit `core_type` override support).

2. **Static Topological Deadlock-Cycle Verification (`_validate_no_schedule_cycle`)**:
   - Because workers consume statically assigned FIFO queues, a cycle combining intra-worker program-order edges (`queue[k] -> queue[k + 1]`) and inter-task scoreboard dependency edges (`producer_tile -> consumer`) would deadlock at runtime.
   - Host scheduling runs Kahn's topological sort on the combined execution graph and rejects any cyclic schedule before queue encoding or kernel launch.

3. **1D Compact Prefix-Sum Scoreboard & `task_sb_base`**:
   - `_encode_ascend_queues` collects all unique operator instances `(layer_id, task_id)` and their `num_tiles` (plus any valid external producer references `(dep.layer_id, dep.task_id, dep.end_tiles)`), verifies `num_tiles` consistency per `(layer_id, task_id)`, and computes a deterministic sorted prefix sum:
     ```text
     op_sb_base[(layer_id, task_id)] -> int   (tight contiguous offset)
     total_logical_slots = max(1, sum(op_tiles.values()))
     ```
   - `ScoreboardLayout((total_logical_slots,), ...)` allocates a 1D compact logical scoreboard of `total_logical_slots` `int32` cells instead of a sparse 3D `(max_layer + 1, max_task + 1, max_tiles)` tensor, eliminating wasted device memory and `.zero_()` overhead when one operator has significantly more tiles than others.
   - Each dependency entry encodes a flat half-open interval `[op_sb_base[dep_op] + dep.start_tiles, op_sb_base[dep_op] + dep.end_tiles)` in `task_deps_tensor`.
   - Each Ascend work-queue entry pre-stores `task_sb_base` directly in descriptor slot `[1]`:
     ```text
     [0] task_type | [1] task_sb_base | [2] task_id | [3] tile_id_or_start | [4] dep_l | [5] dep_r | io_tensors... | extra_params...
     ```
   - On device, `Scoreboard.release_tile(task_base_info, tile_id)` resolves the exact scoreboard address in one addition and one multiply without 3D indexing metadata:
     ```python
     slot = self.scoreboard_table + (task_base_info.task_sb_base + tile_id) * self.SLOT_STRIDE
     dl.ascend.st_dev(slot, self.TILE_READY_SIGNAL)
     ```

---

## 2. Parameter Ownership & Minimal 8-Arg Runtime ABI

Protocol and hardware constants live in [`scoreboard_layout.py`](../../mega_triton_kernel/core/scoreboard_layout.py) as single sources of truth (no environment-variable switches):

| Parameter / Constant | Classification | Value / Binding | Rationale |
| --- | --- | --- | --- |
| `SCOREBOARD_DEP_STRIDE` | Protocol constant | `2` (`tl.constexpr(2)`) | Every dependency row is `(start_slot, end_slot)`. |
| `ASCEND_SCOREBOARD_SLOT_STRIDE` | Hardware preset constant | `1` (`tl.constexpr(1)`) | Ascend 950 direct device store/load (`dl.ascend.st_dev`) permits compact stride `1`; editing this constant changes `_dsl_src` and invalidates `compile_dispatch`. |
| `TILE_READY_SIGNAL` | Protocol constant | `1` (`tl.constexpr(1)`) | Fixed readiness sentinel cleared by `scoreboard.zero_()` between launches. |
| `task_sb_base` | Per-task queue descriptor `[1]` | Precomputed `int32` | Eliminates `MAX_TASK_ID` and `MAX_NUM_TILES_PER_OP` from kernel arguments and device arithmetic. |
| `INT_PER_TASK` | Kernel runtime scalar `i32` | `wq_tensor.shape[2]` | Allows descriptor width variation without recompilation. |
| `num_active_blocks` | Kernel runtime scalar `i32` | `builder.num_logical_blocks` | Allows dynamic grid width / shape bucketing with zero recompilation. |

Resulting `MEGA_TRITON_KERNEL` signature contains **8 arguments** (`6` device pointers + `2` runtime `i32` scalars):

```python
_SCOREBOARD_KERNEL_SIGNATURE = {
    "aic_wq": "*u32",
    "aiv_wq": "*u32",
    "aic_counts": "*i32",
    "aiv_counts": "*i32",
    "scoreboard_ptr": "*i32",
    "task_deps_ptr": "*i32",
    "INT_PER_TASK": "i32",
    "num_active_blocks": "i32",
}
```

Changing input tensor shapes, tile counts, operator counts, layer counts, or active MIX block counts hits `compile_dispatch` with zero recompilation.

---

## 3. Standalone Task Operator Export & Linking Isolation

Inlining heterogeneous matrix (AIC) and vector (AIV) task kernels directly into the AST of `MEGA_TRITON_KERNEL` couples register/UB allocation across operators and forces coarse whole-kernel `inject_barrier_all=True` synchronization. The standalone export pipeline (`backends/ascend_op_exports.py`) provides compilation and linking isolation matching the Blade route:

1. **Compute / Synchronization Separation**:
   - Each supported pure Triton task (`MLPFC1Task`, `MLPFC2Task`, `LinearTask`, `QKVProjTask`, `OProjTask`, `SiLUMulUpTask`, `AddTask`) is wrapped into a standalone `@triton.jit` function under the pure-scalar ABI:
     ```python
     EXPORT_SIGNATURE = {"io_tensors_u64": "u64", "tile_id": "i32"}
     ```
   - Exported wrappers reconstruct `TensorDesc` views inside `with al.scope(core_mode="cube" | "vector"):` and execute only tile math (`tile_wise_matmul_compute`, `act_mul_up_tile_compute`, `add_tile_compute`). They never import or touch `Scoreboard`.
   - Each specialization carries deterministic symbol identity `td_sb_<op_name>_<config_tag>_<hash8>` and independent per-op compiler flags (`multibuffer`, `num_stages`, etc.).

2. **TA Object Export & Caching**:
   - `ascend_op_exports` compiles each unique specialization with `triton.compile(ASTSource(fn, EXPORT_SIGNATURE), target=GPUTarget("npu", arch, warp_size), options={..., "emit": "obj", "output_file": export_dir, "export_symbol": symbol})`, producing a relocatable ELF64 device object (`.o`) pinned via `triton_dist.language.extra.ascend.device_export.DeviceFunction`.
   - Handles are memoized in-process (`_EXPORTED_OP_CACHE`) and content-addressed on disk under Triton's cache directory (`sb_op_exports/<arch>/`).

3. **Outer Dispatch Invocation & Safe Removal of `inject_barrier_all`**:
   - During dispatch code generation, exported task arms emit only pointer conversion, external call dispatch, and tile release:
     ```python
     io_u64 = task_base_info.io_tensors_ptr.to(tl.uint64)
     dl.ascend.mk_dispatch_arm_call(
         _export_<symbol>,
         [io_u64, task_base_info.tile_id_or_start],
         bind_sub_block=-1,
     )
     scoreboard.release_tile(task_base_info, task_base_info.tile_id_or_start)
     ```
   - `AscendBackend` binds `_export_<symbol> = tl.constexpr(fn)` into the generated module and passes `libraries=tuple(exported_functions)` to `compile_dispatch(...)`.
   - TA's `mk_dispatch_arm_call` registers `hivm.custom` ops referencing each pinned `.o` (`device_object` SHA-256) so `MegaKernelBackend` / TA device linker links them safely and `dispatch_artifact_key` invalidates the outer dispatch cache whenever any exported `.o` content hash changes.
   - Because outer `MEGA_TRITON_KERNEL` contains only queue indexing, scoreboard polling/release, and `mk_dispatch_arm_call`, `inject_barrier_all=True` is omitted from outer `compile_options` in exported mode (retained only when falling back to inline task codegen).

---

## 4. GPU (CUDA) vs Ascend (NPU) Design Comparison

| Dimension | GPU (CUDA) Route | Ascend (NPU) Decentralized Route |
| --- | --- | --- |
| Scheduler | `enque_tasks` (round-robin / zig-zag / runtime atomic queue) | `enque_tasks_ascend` (core-affine AIC $N$ + AIV $2N$ queues + Kahn cycle check) |
| Work Queue Header (`[0..5]`) | `[task_type, layer_id, task_id, tile_id_or_start, dep_l, dep_r]` | `[task_type, task_sb_base, task_id, tile_id_or_start, dep_l, dep_r]` |
| Scoreboard Geometry | Sparse 3D `(max_layer + 1, max_task + 1, max_tiles)` | Compact 1D `(total_logical_slots,)` prefix sum via `ScoreboardLayout` |
| Kernel Runtime ABI | 12+ args (`INT_PER_DEPS`, `INT_PER_TASK`, `MAX_TASK_ID`, `MAX_NUM_TILES_PER_OP`, `MAX_NUM_TENSOR_DIMS`, `NUM_SMS`, `num_warps` as `tl.constexpr`) | 8 args: 6 device pointers + `INT_PER_TASK` + `num_active_blocks` (`i32`, non-`constexpr`) |
| Synchronization Primitives | Inline PTX `ld.acquire.gpu` / `__syncthreads` / `st.release.gpu` | `tl.load` + `al.compile_hint(..., "DO_NOT_DCE")` + `dl.ascend.st_dev` |
| Operator Lowering | Single whole-kernel AST inline | Independent TA `.o` exports (`emit="obj"`) linked via `mk_dispatch_arm_call` + `libraries` |
| Isolation Boundary | Shared `core/` & `tasks/`; CUDA branches in `cuda.py`, `code_generator.py`, `task_context.py`, `scheduler.py` untouched | `backends/ascend.py`, `backends/ascend_op_exports.py`, Ascend-only `if _IS_ASCEND` / `npu` branches |

---

## 5. Forward Evolution Roadmap for GLM-5.2 Inference

1. **M2 — Epoch-Based Zero-Free Scoreboard & `mix_mailbox` Three-Track Coordination**:
   - Replace `builder.scoreboard.zero_()` + constant signal `1` with monotonic per-launch `epoch` tokens (`st_dev(slot, epoch)` / wait `>= epoch`), eliminating host/device scoreboard clearing latency between decode steps.
   - Introduce `mix_mailbox` coordination across AIC, AIV0, and AIV1 sub-tracks for intra-op Cube-Vector pipelining without spilling full-tile synchronization through global memory.

2. **M3 — Hybrid Static/Dynamic Pool & Zero-AICPU MoE Inactive-Expert Skipping**:
   - Support dynamic MoE routing where tokens select sparse active experts on device without AICPU round-trips: inactive expert descriptors / slots are skipped locally by checking token counts against per-expert readiness in the combined static + dynamic scoreboard pool.
