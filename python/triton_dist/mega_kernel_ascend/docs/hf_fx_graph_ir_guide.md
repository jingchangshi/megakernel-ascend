# HuggingFace `torch.fx` → Two-Tier `StageGraphIR` → `models_blade` Pipeline Guide

This guide documents the end-to-end HuggingFace (`transformers`) model compilation and execution pipeline implemented on `feat/hf-fx-graph-ir` atop `models_blade` core (`weights/`, `providers/`, `engine/`).

---

## 1. Architecture Overview & Layering Boundaries

The pipeline cleanly separates **generic compiler infrastructure** from **model-specific adapters**:

```
HF Checkpoint / PreTrainedConfig
        │
        ├─► CheckpointManifest.from_dir()     (zero-payload safetensors header scan)
        │
        ├─► with torch.device("meta"): AutoModelForCausalLM.from_config(...)
        │         │
        │         ▼
        │   LeafModuleFXTracer.trace()        (real torch.fx tracing; coarse leaves frozen)
        │         │
        │         ▼
        │   StageGraphIR [unsharded, logical_fp]         (Tier-H semantic SSA graph)
        │         │
        │         ├─► ParallelPartitionPass              (→ rank_local, inserts ir.collective)
        │         ├─► QuantSpecializationPass            (→ quantized_abi Tier-L + ParameterSpecs)
        │         └─► ProviderSelectionPass              (static provider & MoE fusion annotation)
        │         │
        │         ▼
        │   StageGraphIR [rank_local, quantized_abi]     (Verified Tier-L SSA graph)
        │         │
        │         ▼
        │   BladeIREmitter.emit()                        (BladeGraphBuilder / CompiledSessionBuilder)
        │         │
        │         ▼
        │   GraphIRRuntime                               (aicpu & decentralized NPU execution)
```

### Enforced AST Layering Invariants
Verified mechanically by `test/host/test_blade_layering_and_parity.py`:
- Core packages under `models_blade/` (`ir/`, `frontend/`, `passes/`, `backend/`, `weights/`, `providers/`, `engine/`) **never** import `models_blade.models.*`.
- No core `.py` file (including string literals and docstrings) may contain model-specific tokens (`glm5_2`, `glm52`, `glm5.2`, `models_blade.models`, `mla_kc`, `mla_vc`, `kv_b_proj`).
- All architecture-specific logic (e.g. `GlmMoeDsaForCausalLM`, cross-layer `IndexShare`, `mla_kc`/`mla_vc` derivation) lives strictly under `models_blade/models/<arch>/hf_adapter.py` and plugs into `models_blade/frontend/registry.py`.
- All new core subpackages (`ir`, `frontend`, `passes`, `backend`) are registered in `python/setup.py:get_packages()`.

---

## 2. Module Responsibilities

| Package / Module | Responsibility |
| --- | --- |
| `models_blade/ir/{types,ops,graph,verifier}.py` | Immutable SSA container `StageGraphIR`, `ExecutionSpec`, `IRTensor`, `IROpNode`, Tier-H & Tier-L op vocabularies, zero-copy `ir.view`/`ir.reshape`, explicit `outputs` Live-Out map, diagnostic `records`, and `IRVerifier`. |
| `models_blade/frontend/manifest.py` | `CheckpointManifest`: parses `config.json`, `model.safetensors.index.json` (including `metadata.random_layer_templates`), and raw safetensors JSON headers via 8-byte length prefix — **zero** weight payload reads (`safetensors.safe_open` is never called). Infers `bf16` / `w8a8_mxfp8` / `w4a8_mxfp` per module. |
| `models_blade/frontend/registry.py` | `HFArchitectureAdapter` ABC and `register_hf_architecture` / `get_hf_architecture` / `resolve_model_type` plugin registry. |
| `models_blade/frontend/fx_tracer.py` | `LeafModuleFXTracer(torch.fx.Tracer)` + `export_hf_stage_graph(...)`. Unwraps `@functools.wraps` decorators on `forward()`, handles `**kwargs` and fixed-arity tuple leaf returns, instantiates HF models under `torch.device("meta")`, traces real `fx.GraphModule`, and emits verified Tier-H `StageGraphIR`. |
| `models_blade/passes/parallel_partition.py` | `ParallelPartitionPass`: shards unsharded Tier-H modules to rank-local shapes (TP/EP), inserts `ir.collective` (`all_reduce` / `all_gather`), transitions `sharding_state: unsharded -> rank_local`. Idempotent when already `rank_local`. |
| `models_blade/passes/quant_specialization.py` | `QuantSpecializationPass`: delegates to the registered `HFArchitectureAdapter.expand_quantized_tier_h` to lower rank-local Tier-H ops into quantized Tier-L ops, `ParameterSpec`s, and `ir.view`/`ir.reshape`, transitioning `quant_state: logical_fp -> quantized_abi`. Idempotent when already `quantized_abi`. |
| `models_blade/passes/provider_selection.py` | `ProviderSelectionPass` + `normalize_op_backends` (supports `{"*": "td"|"auto"|"ascendc"}`) + `use_moe_ub_for_policy`: statically annotates each Tier-L node with `provider` and `fusion_mode` aligned with `providers/contracts.py` and `providers/routed_builder.py`, and validates `inactive_expert_groups`. |
| `models_blade/passes/pipeline.py` | `run_pass_pipeline`: runs `ParallelPartitionPass -> QuantSpecializationPass -> ProviderSelectionPass` with `IRVerifier.verify()` around every pass. |
| `models_blade/backend/emitter.py` | `BladeIREmitter`: consumes verified Tier-L `StageGraphIR`, materializes parameters/constants/inputs in exact `param_init_order`, emits `builder.make_*` calls, registers `inactive_expert_groups`, and binds `ctx.record` / `ctx.retain_output` directly from `graph.records` and `graph.outputs`. |
| `models_blade/backend/runner.py` | `GraphIRRuntime`: model-agnostic compilation/replay session manager directly reusing `models_blade/engine/` (`CompiledSessionBuilder`, `RuntimePlan`, `ModelCache`, `_ReplayPlan`, `graph_cache_key`, `SymmetricMemory`). Supports `execution_backend="aicpu"` and `"decentralized"`. |
| `models_blade/models/glm5_2/hf_adapter.py` | Registers `model_type="glm_moe_dsa"` (`GlmMoeDsaHFAdapter`) and exports `build_glm5_2_hf_ir_graph` and `Glm52HFGraphRuntime` (reusing `weight_loader.py`, `weight_layout.py` `mla_kc`/`mla_vc` derivers, and `PagedKVState`). |

---

## 3. `StageGraphIR` Schema & Verification Contracts

### State Machine
1. **Frontend output**: `sharding_state="unsharded"`, `quant_state="logical_fp"` (Tier-H ops: `ir.embedding`, `ir.rms_norm` with optional residual fusion, `ir.linear`, `ir.paged_sparse_latent_attn`, `ir.swiglu_mlp`, `ir.routed_moe`, `ir.collective`).
2. **After `ParallelPartitionPass`**: `sharding_state="rank_local"`, `quant_state="logical_fp"`.
3. **After `QuantSpecializationPass`**: `sharding_state="rank_local"`, `quant_state="quantized_abi"` (Tier-L ops 1-to-1 with `BladeGraphBuilder.make_*` + `ir.view`/`ir.reshape`).
4. **After `ProviderSelectionPass`**: every Tier-L node carries static `provider` and `fusion_mode`.

### `IRVerifier.verify(graph)` Invariants
- Valid `stage` (`prefill | decode`), `sharding_state`, `quant_state`, and state ordering (`quantized_abi` requires `rank_local` and zero remaining Tier-H compute ops).
- Strict SSA single-definition and define-before-use across topological `nodes`.
- `ir.view` and `ir.reshape` byte conservation (`src.nbytes == dst.nbytes`; `ir.reshape` also preserves `dtype` and `numel`).
- Parameter specs match tensor `(shape, dtype, layout)` and `param_init_order` has no duplicates or missing refs.
- All `inputs`, `outputs` (Live-Out), `records`, and `inactive_expert_groups` reference valid defined tensors / node indices.

---

## 4. Extending to Another HuggingFace Architecture

1. Subclass `HFArchitectureAdapter` in `models_blade/models/<new_arch>/hf_adapter.py`.
2. Implement `prepare_config`, `is_leaf_module`, optional `leaf_return_arity` & `trace_concrete_args`, `lower_fx_to_stage_ir`, and `expand_quantized_tier_h`.
3. Register the plugin via `register_hf_architecture("<hf_model_type>", NewArchHFAdapter)` and import it in `models_blade/models/<new_arch>/__init__.py`.
4. Reuse `export_hf_stage_graph`, `run_pass_pipeline`, `BladeIREmitter`, and `GraphIRRuntime` with zero changes to `models_blade/{ir,frontend,passes,backend}/`.

---

## 5. Verification Commands & Results

All builds, host unit tests, and NPU runs are executed through AgentGates (`AGENTS.md`):

### Host Gates (Layering + Packaging + Byte-Exact Parity + Full Host Regression)
```bash
AG=/home/s00653124/workspace/AgentGates/.venv/bin/agent-gates
SRC=$(git rev-parse --show-toplevel)
"$AG" run --adapter megakernel-npu --source "$SRC" --gate megakernel-npu-cpu --json
```
- **Gate 1 (`test_blade_layering_and_parity.py`)**: 0 reverse imports, 0 forbidden model tokens across all core modules (`ir/`, `frontend/`, `passes/`, `backend/`, `weights/`, `providers/`, `engine/`), `python/setup.py` wheel package list complete.
- **Gate 2 (`test_hf_fx_graph_ir_parity.py`)**:
  - Verified real `transformers.GlmMoeDsaForCausalLM` tracing on `meta` device via `LeafModuleFXTracer`.
  - Verified `IRVerifier` negative cases, Pass idempotency, and zero-payload `CheckpointManifest` scans on both synthetic (`glm5_2_random_checkpoint`) and real local (`/data/share/GLM-5.2-w4a4c8-mxfp4/layers5-nextn`) checkpoints.
  - Verified **100% byte-for-byte parity** (`_op_table`, `tiling_report_json`, `build_opgraph()` bytes, and diagnostic record boundaries) against handwritten `build_glm5_2_graph` across all 4 configurations:
    - `(layers=4, tokens=1, tp_size=1, ep_size=1)`
    - `(layers=4, tokens=8, tp_size=1, ep_size=1)`
    - `(layers=4, tokens=8, tp_size=8, ep_size=1)`
    - `(layers=4, tokens=8, tp_size=1, ep_size=8)`
- **Gate 3 (Full Host Suite)**: `139/139 PASS` (`0 failed`, `0 skipped`).

### NPU E2E Parity Gate (`aicpu` + `decentralized`, `atol=0, rtol=0`)
Register `python/triton_dist/mega_kernel_ascend/test/models/test_hf_graph_ir_glm5_2_npu.py` in `MEGAKERNEL_NPU_DEVICE_TESTS` (via `--env-file`) and run:
```bash
"$AG" run --adapter megakernel-npu --source "$SRC" \
  --env-file <ENV_WITH_DEVICE_TEST> \
  --gate megakernel-npu-device --device-id <AUTHORIZED_CARD_ID> --json
```
Verified on Ascend950PR (`CANN 9.3.0`, `torch 2.7.1`, `torch_npu 2.7.1.post4`):
- **Test A (4-layer deterministic MXFP8+W4A8 safetensors fixture, 8-token Prefill + 4-step 1-token Decode)**:
  - `execution_backend="aicpu"`, `op_backends={"*": "td"}`: exact `torch.equal` (`atol=0, rtol=0`, zero NaN/Inf) on `logits` and `final_hidden` for every step.
  - `execution_backend="decentralized"`, `op_backends={"*": "td"}`: exact `torch.equal` (`atol=0, rtol=0`, zero NaN/Inf) on `logits` and `final_hidden` for every step.
  - `execution_backend="decentralized"`, `op_backends={"*": "auto"}`: exact `torch.equal` (`atol=0, rtol=0`, zero NaN/Inf) on `logits` and `final_hidden` for every step.
- **Test B (Real local checkpoint `/data/share/GLM-5.2-w4a4c8-mxfp4/layers5-nextn`, zero-payload `CheckpointManifest` scan + 4-layer crop, 8-token Prefill + 4-step Decode)**:
  - TP1 (`tp_size=1`, `decentralized`, `op_backends={"*": "td"}`): exact `torch.equal` (`atol=0, rtol=0`, zero NaN/Inf).
  - Logical TP8 (`tp_size=8`, `disable_communication=True`, `decentralized`, `op_backends={"*": "td"}`): exact `torch.equal` (`atol=0, rtol=0`, zero NaN/Inf).
