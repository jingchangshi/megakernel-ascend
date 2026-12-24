# HuggingFace `torch.fx` → Symbolic Two-Tier `StageGraphIR` → `models_blade` Pipeline Guide

This guide documents the end-to-end HuggingFace (`transformers`) model compilation and execution pipeline on `feat/hf-fx-graph-ir` atop `models_blade` core (`weights/`, `providers/`, `engine/`).

---

## 1. Architecture Overview & Layering Boundaries

The pipeline separates **generic compiler infrastructure** from **architecture-private plugins**, tracing each HuggingFace model **exactly once** into a symbolic mother graph and specializing concrete runtime buckets without re-tracing:

```
HF Checkpoint / PreTrainedConfig
        │
        ├─► CheckpointManifest.from_dir()     (zero-payload joint weight + scale header scan)
        │
        ├─► with torch.device("meta"): AutoModelForCausalLM.from_config(...)
        │         │
        │         ▼
        │   LeafModuleFXTracer.trace()        (single real torch.fx trace; coarse leaves frozen)
        │         │
        │         ▼
        │   StageGraphIR [symbolic, unsharded, logical_fp]       (Tier-H semantic SSA graph)
        │         │
        │         ├─► ParallelPartitionPass                      (→ rank_local, inserts ir.collective)
        │         ├─► QuantSpecializationPass (Phase A + B)      (→ quantized_abi Tier-L mother graph)
        │         └─► ProviderSelectionPass                      (static provider & MoE fusion policy)
        │         │
        │         ▼
        │   StageGraphIR.specialize_shapes(                      (zero-retrace per-bucket concrete IR:
        │       {num_tokens, active_blocks, capacity_blocks},     algebraic dim eval + unused port prune)
        │       prune_unused_inputs=True,
        │   )
        │         │
        │         ▼
        │   BladeIREmitter.emit()                                (BladeGraphBuilder / CompiledSessionBuilder)
        │         │
        │         ▼
        │   GraphIRRuntime (fx_trace_count == 1)                 (aicpu & decentralized NPU execution)
```

### Enforced AST Layering Invariants
Verified mechanically by `test/host/test_blade_layering_and_parity.py`:
- Core packages under `models_blade/` (`ir/`, `frontend/`, `passes/`, `backend/`, `weights/`, `providers/`, `engine/`) **never** import `models_blade.models.*`.
- No core `.py` file (including string literals and docstrings) may contain model-specific tokens (`glm5_2`, `glm52`, `glm5.2`, `models_blade.models`, `mla_kc`, `mla_vc`, `kv_b_proj`).
- All architecture-specific logic lives strictly under `models_blade/models/<arch>/hf_adapter.py` and registers via `models_blade/frontend/registry.py`.
- All core subpackages (`ir`, `frontend`, `passes`, `backend`) are registered in `python/setup.py:get_packages()`.

---

## 2. Module Responsibilities

| Package / Module | Responsibility |
| --- | --- |
| `models_blade/ir/symbolic.py` | Immutable affine symbolic dimension algebra (`SymVar`, `SymExpr`, `SymAdd`, `SymMul`, `SymFloorDiv`, `SymAlignUp`, `SymMax`, `SymMin`, `align_up`, `sym_equal`, `eval_dim`, `eval_shape`) and standard symbols `SYM_TOKENS`, `SYM_ACTIVE_BLOCKS`, `SYM_CAPACITY_BLOCKS`. |
| `models_blade/ir/{types,ops,graph,verifier}.py` | SSA container `StageGraphIR` with `DimLike` shapes, `is_symbolic`, `specialize_shapes(..., prune_unused_inputs=...)`, explicit Live-Out `outputs`, diagnostic `records`, and dual symbolic/concrete `IRVerifier`. |
| `models_blade/frontend/manifest.py` | `CheckpointManifest`, `WeightQuantInfo`, `CheckpointFormatError`, `UnsupportedCheckpointQuantError`: zero-payload safetensors header scanner performing **joint `(weight, scale)` format detection** (`bf16`, `w8a8_mxfp8`, `w4a8_mxfp`, `fp8_blockwise`, `int8_per_channel`). |
| `models_blade/frontend/registry.py` | `HFArchitectureAdapter` ABC with per-op custom hooks (`supports_custom_tier_h_op`, `declare_custom_tier_h_params`, `lower_custom_tier_h_node`) and `register_hf_architecture` / `get_hf_architecture` / `resolve_model_type`. |
| `models_blade/frontend/fx_tracer.py` | `LeafModuleFXTracer(torch.fx.Tracer)` + `export_hf_stage_graph(..., symbolic=False)`: unwraps `@functools.wraps` decorators, handles `**kwargs` and fixed-arity tuple leaf returns, instantiates HF models under `torch.device("meta")`, and emits verified Tier-H `StageGraphIR`. |
| `models_blade/passes/parallel_partition.py` | `ParallelPartitionPass`: shards unsharded Tier-H modules to rank-local shapes (TP/EP), inserts `ir.collective` (`all_reduce` / `all_gather`), works on both concrete and symbolic shapes. Idempotent when `rank_local`. |
| `models_blade/passes/quant_builders.py` | Model-agnostic `QuantLoweringContext`: `decl_param`, `decl_const`, `decl_mxfp8`, `decl_w4a8`, `decl_mlp_proj`, `resolve_module_scheme`, `emit_view`, `emit_reshape`, `emit_dyn_mx_quant`, `emit_mxfp8_proj`, `emit_w4a8_proj`, `emit_bf16_linear`. |
| `models_blade/passes/quant_specialization.py` | Two-phase `QuantSpecializationPass`: Phase A declares parameters in `ctor_order` (preserving deterministic `param_init_order` and synthetic addresses); Phase B lowers all 7 built-in generic Tier-H ops (`ir.embedding`, `ir.rms_norm`, `ir.linear`, `ir.swiglu_mlp`, `ir.routed_moe`, `ir.collective`, `ir.add`) natively and delegates only architecture-private ops to adapter hooks. |
| `models_blade/passes/provider_selection.py` | `ProviderSelectionPass` + `normalize_op_backends` (supports `{"*": "td"|"auto"|"ascendc"}`) + `use_moe_ub_for_policy`: statically annotates Tier-L nodes with `provider` and `fusion_mode`, validating `inactive_expert_groups`. |
| `models_blade/backend/emitter.py` | `BladeIREmitter`: consumes verified concrete Tier-L `StageGraphIR`, emits `builder.make_*` calls, registers `inactive_expert_groups`, and binds `ctx.record` / `ctx.retain_output`. Rejects unspecialized symbolic graphs. |
| `models_blade/backend/runner.py` | `GraphIRRuntime`: model-agnostic compilation/replay session manager reusing `models_blade/engine/`. Compiles one symbolic Tier-L mother graph (`fx_trace_count == 1`) and calls `specialize_shapes()` per `(stage, num_tokens, active_blocks, capacity_blocks)` bucket. |
| `models_blade/models/glm5_2/hf_adapter.py` | Registers `model_type="glm_moe_dsa"` (`GlmMoeDsaHFAdapter`) owning only MLA/DSA `ir.paged_sparse_latent_attn` custom hooks (`mla_kc`/`mla_vc`, `IndexShare`, `DSAIndexer`); delegates all Embedding/RMSNorm/MLP/MoE/LMHead/Collective lowering to `models_blade/passes/`. Exports `build_glm5_2_hf_ir_graph` and `Glm52HFGraphRuntime`. |

---

## 3. Symbolic Dimensions & `specialize_shapes()`

- **Logical vs. physical KV block separation**:
  - `block_tables` has shape `(1, SYM_ACTIVE_BLOCKS)` (logical active block span).
  - `k_cache.{l}` has shape `(SYM_CAPACITY_BLOCKS, 128, 1, record_bytes)`.
  - `index_k_buffer.{l}` has shape `(SYM_CAPACITY_BLOCKS * 128, index_head_dim)`, whose `ir.reshape` target simplifies algebraically via `(SYM_CAPACITY_BLOCKS * 128) // 128 == SYM_CAPACITY_BLOCKS` to `(SYM_CAPACITY_BLOCKS, 128, 1, index_head_dim)` — eliminating any `-1` runtime reshape workaround.
- **Zero-retrace specialization**:
  - `StageGraphIR.specialize_shapes({"num_tokens": T, "active_blocks": B_act, "capacity_blocks": B_cap}, prune_unused_inputs=True)` evaluates all tensor shapes, symbolic `init_value`s (e.g. `q_seq_len`), and dynamic node attributes (`order` alignment, EP `comm_bytes`, `lanes`), prunes unused external input ports at the IR level, refreshes `ProviderSelectionPass`, and runs `IRVerifier.verify()`.
  - When `capacity_blocks` is omitted, it defaults to `active_blocks` (preserving 100% byte-for-byte `opgraph.bin` parity with `build_glm5_2_graph`).

---

## 4. Joint `(Weight, Scale)` Format Detection (`CheckpointManifest`)

`CheckpointManifest.inspect_weight_quant(weight_key)` inspects each weight header jointly with its companion scale header (`.weight_scale`, `.weight_scale_inv`, `w13_weight_scale`, `w2_weight_scale`):

| Detected `scheme` | Weight Header | Companion Scale Header | Backend Action |
| --- | --- | --- | --- |
| `bf16` | `BF16 / F16 / F32` | None (present scale → `CheckpointFormatError`) | Native BF16 projection |
| `w8a8_mxfp8` | `F8_E4M3` | `U8 / I8 / F8_E8M0` with row bytes matching `ceil(K/32)` or `2*ceil(K/64)` | Native MXFP8 matmul |
| `w4a8_mxfp` | `U8 / I8` (2×FP4 packed, `K = 2 * inner`) | `U8 / I8 / F8_E8M0` with row bytes matching `ceil(K/32)` or `2*ceil(K/64)` | Native W4A8 matmul / grouped W4A8 |
| `fp8_blockwise` | `F8_E4M3` | `F32 / BF16 / F16` 2D block scale (e.g. `[ceil(N/128), ceil(K/128)]`) | `UnsupportedCheckpointQuantError` in `QuantSpecializationPass` |
| `int8_per_channel` | `I8 / U8` | `F32 / BF16 / F16` `[N]` or `[N, 1]` | `UnsupportedCheckpointQuantError` in `QuantSpecializationPass` |
| Missing scale | `F8_E4M3 / U8 / I8` | Absent | `CheckpointFormatError` immediately |

---

## 5. Extending to Another HuggingFace Architecture

1. Subclass `HFArchitectureAdapter` in `models_blade/models/<new_arch>/hf_adapter.py`.
2. Implement `prepare_config`, `is_leaf_module`, optional `leaf_return_arity` / `trace_concrete_args`, and `lower_fx_to_stage_ir(..., symbolic=...)`.
3. Only if the architecture introduces a custom Tier-H op (e.g. custom sparse latent attention), override `supports_custom_tier_h_op`, `declare_custom_tier_h_params`, and `lower_custom_tier_h_node` reusing `QuantLoweringContext`. Standard Embedding / RMSNorm / Dense SwiGLU MLP / Routed MoE / Linear / LMHead / Collective ops are lowered automatically by `QuantSpecializationPass` with zero model code.
4. Register via `register_hf_architecture("<hf_model_type>", NewArchHFAdapter)`.

---

## 6. Verification Commands & Results

All builds, host unit tests, and NPU runs are executed through AgentGates (`AGENTS.md`):

### Host Gates (Layering + Packaging + Symbolic Byte-Exact Parity + Joint Manifest + Full Host Regression)
```bash
AG=/home/s00653124/workspace/AgentGates/.venv/bin/agent-gates
SRC=$(git rev-parse --show-toplevel)
"$AG" run --adapter megakernel-npu --source "$SRC" --gate megakernel-npu-cpu --json
```
- **AST & Packaging Gate (`test_blade_layering_and_parity.py`)**: 0 reverse imports, 0 forbidden model tokens across all core modules (including `ir/symbolic.py` and `passes/quant_builders.py`), `python/setup.py` wheel package list complete.
- **HF FX & Symbolic IR Parity Suite (`test_hf_fx_graph_ir_parity.py`)**:
  - Zero-custom-code synthetic virtual architecture (`ir.embedding -> ir.rms_norm -> ir.swiglu_mlp -> ir.routed_moe -> ir.linear -> ir.collective`) lowered cleanly to MXFP8 + W4A8 Tier-L.
  - Single-trace symbolic mother graph (`LeafModuleFXTracer.trace` call count strictly `== 1`) specialized to `(T=1, B=16, B_cap=16)` and `(T=8, B=16, B_cap=16)` achieves **100% byte-for-byte parity** (`build_opgraph()`, `tiling_report_json`, `_op_table`) against handwritten `build_glm5_2_graph`; `(T=8, B=1, B_cap=32, prune_unused_inputs=True)` evaluates `index_k_buffer` reshape to exact `(32, 128, 1, 128)` and prunes unused cache ports.
  - All 4 configurations `(4,1,tp=1,ep=1)`, `(4,8,tp=1,ep=1)`, `(4,8,tp=8,ep=1)`, `(4,8,tp=1,ep=8)` maintain 100% byte-for-byte `opgraph.bin` parity.
  - Joint `(weight, scale)` manifest verification covers `bf16`, `w8a8_mxfp8`, `w4a8_mxfp`, GPU `fp8_blockwise`, `int8_per_channel`, missing scale, and ambiguous BF16+scale headers.
- **Full Host Suite**: `142/142 PASS` (`0 failed`, `0 skipped`).

### NPU E2E Parity Gate (`aicpu` + `decentralized`, `atol=0, rtol=0`, `fx_trace_count == 1`)
Register `python/triton_dist/mega_kernel_ascend/test/models/test_hf_graph_ir_glm5_2_npu.py` in `MEGAKERNEL_NPU_DEVICE_TESTS` (via `--env-file`) and run:
```bash
"$AG" run --adapter megakernel-npu --source "$SRC" \
  --env-file <ENV_WITH_DEVICE_TEST> \
  --gate megakernel-npu-build --gate megakernel-npu-cpu --gate megakernel-npu-device \
  --device-id <AUTHORIZED_CARD_ID> --json
```
Verified on Ascend950PR (`CANN 9.3.0`, `torch 2.7.1`, `torch_npu 2.7.1.post4`) across both Test A (4-layer deterministic MXFP8+W4A8 safetensors: `aicpu-td`, `decentralized-td`, `decentralized-auto`) and Test B (real `/data/share/GLM-5.2-w4a4c8-mxfp4/layers5-nextn`: TP1 and logical TP8 `--disable-comm`):
- Every Prefill (`T=8`) and Decode (`T=1`, 4 steps) `logits` and `final_hidden` satisfies exact `torch.equal` (`atol=0, rtol=0`, zero NaN/Inf).
- Every `Glm52HFGraphRuntime` instance maintains `runtime.fx_trace_count == 1` across both Prefill (`T=8`) and Decode (`T=1`) buckets.
