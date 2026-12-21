# GLM5.2 reference contract

Baseline: blockrt/models/glm_5_2 at b3d366423633c05d2530e5b39a048c6b9a566ea0.
The reference checkout is read-only. This package expresses the same logical
model through TD/Blade builders. Ordinary MXFP8 projections return FP32;
trans-B projections return BF16. Packed KV records are byte records, not a
homogeneous numerical array.

Model code does not inspect backend selection. The model commit supplies the
AscendC reference path; the separate BYPASS commit adds provider selection and
direct TD implementations that preserve the reference tensor ABI.

The executable public facades follow the reference Golden API: use
`Glm52MegaKernel` for the target runtime and `Glm52MTPMegaKernel` for the MTP
runtime. `Glm52GraphModel` is graph construction only and is not an executable
replacement for either facade. Graph modules are materialized with the active
builder during capture; callers do not construct a builder-less model and do
not rely on runtime reflection to replace its builder.
Provider replacement uses native TD builders and the existing tensor storage;
it does not insert casts, weight transposes, layout conversions or publication
copies. Defaults remain AscendC, including ordinary `rms_norm` in target and MTP
captures. Explicit `td` selection raises for incompatible
calls; `auto` selects TD only when the native contract matches that call.

TD integration includes dense W4A8 through batchmatmul, paged Quant Lightning
Indexer, RMSNorm, dense SwiGLU, dense/grouped SwiGLU group quantization and MoE gating top-k. Gating's padded FP32
scratch belongs to the captured graph rather than an eager side allocation.
Dense quantization requires BF16 `[M, 2*N]` with `N` divisible by 64; its native
outputs are FP8 values, packed E8M0 scales and BF16 origin values. Grouped calls
also consume INT64 cumulative expert counts and producer-ready flags, and
return INT64 completion flags written by the native TD kernel. The grouped
entry schedules one tile per expert. It is used by the separate gate/up then
SwiGLU path (`MK_GLM52_FUSED_GATEUP_SWIGLU=0`); the reference's default fused
gate/up kernel remains a separate operator. LM head uses native `matmul_lmhead` with the original
`[vocab, hidden]` weight, without materializing a transpose.

MTP equal, INT32/BF16 zeros_like, 2-D index_rows, index_3d, select, concat, argmax
and scalar scatter can also select TD. Shape-only reshapes preserve storage.
INT32 index returns both selected and incremented data; BF16 returns the written
selection for both facade values. Model index_3d selects the leading axis of
`[D, H, W]`. Its TD adapter views that tail as one row and uses the one-index
kernel. The separate two-index TD lookup is not the model operator. `auto`
selects this leading-axis path when the call matches.
TD zeros_like writes zeros in the tensor's logical dtype and supports odd BF16
widths without reinterpreting the output as INT32 words.

The following calls do not satisfy the native TD contract:

| Model operator | Native TD contract mismatch |
| --- | --- |
| matmul_mxfp8 | BF16 output versus reference FP32 output |
| matmul_rope | BF16 input versus reference FP32 input |
| scatter_update | BF16 data/INT32 indices versus reference FP8/FP32 caches and INT64 slots |
| grouped_matmul_w4a8 (unfused gate/up) | INT32 [G+1] dependency metadata versus TD INT64 [G]; down projection is supported |
| grouped_matmul_gateup_swiglu_quant | Fused TD output lacks reference gate_up/origin/ready outputs |
| router_projection | FP32 x FP32 -> BF16 versus reference BF16 x BF16 -> FP32 |
| rms_norm_rope_scatter | TD quantizes FP32 directly; reference rounds to BF16 before quantization |
| dynamic_quant_v2 | TD writes scale=1 for zero rows; Golden symmetric quantization writes amax/448, including scale=0 |

These calls are deferred. Explicit TD selection raises with
the mismatch reason; auto uses the reference path where available. This does
not narrow INT64 positions/data for equal or index: those calls still raise,
while INT32 equal and INT32/BF16 index are connected. E8M0
uint8/float8 storage aliases preserve bits and are not numerical casts.

TD selection also remains unavailable for kv_quant_sparse_flash_attention,
which lacks an equivalent native TD entry.
A similarly named kernel is insufficient when its tensor or completion
contract differs; explicit TD selection raises instead.

TD AllReduce uses the upstream publish-then-reduce ABI: local BF16 input, symmetric
stage of `tp_size * input.numel()` elements, and zero-initialized INT32
flags/epochs of `(tp_size + tilecnt) * 16` words. One non-waiting task publishes
every window before dependent reduction tasks run. The adapter grows the
1024-element window in multiples of 256 when needed to stay within the
upstream limit of 768 reduction tiles. Every collective owns its workspaces.
Every TP forward participates in a host rendezvous, including a local cache
hit, so a pool switch or cache invalidation on one rank cannot leave peers
replaying while that rank waits for agreement. This adds host synchronization
to replay. TD AllGather
requires a graph-owned symbolic input: its original producer buffer is
allocated directly in symmetric memory. The native kernel writes
`[tokens, tp_size * local_width]` with publication/completion barriers. There
is no extra copy or layout node; an external input is rejected by explicit TD
selection and stays on AscendC under `auto`.

Provider availability describes an implemented ABI path, not device precision
acceptance. Explicit TD selection must be checked with
test_glm5_2_golden_pipeline.py before
being used as an accepted replacement.

## AscendC collective implementation

AscendC `all_reduce` and `all_gather` both use the existing AscendC bitcode
ABI and host tiling. The planned native collective variants have been removed.
It affects only the AscendC communication routes, independently of `--td`;
explicit TD communication providers keep their own kernels. This is a
communication implementation/workspace comparison, not a kernel-only toggle:
source mode gives each collective a separate stage, retains AllGather's
100 MiB combined workspace (flags at 99 MiB), and isolates the heaps of cached
graphs. Ordinary GM reuse is unchanged. Source AllReduce requires element
counts divisible by TP size; source AllGather inputs must fit below 99 MiB.

Source mode requires **collective cache misses in the same order** on all ranks
because graph-local symmetric heaps are allocated and initialized at capture.
Cache hits still replay the existing Session without an added host rendezvous.
Source workspaces are retained until collective runtime shutdown, including
after cache eviction: local Session completion alone does not prove remote
readers have finished. Shutdown drains local work and joins ranks before
freeing these heaps; failed Sessions use the existing quarantine path. Use
bounded capture layouts for this diagnostic mode. All captured graph workspaces
must fit `GLM52_SHMEM_BYTES` (SHMEM allocator capacity,
default 2 GiB). The native driver header change supports nonzero stage offsets;
its header fingerprint automatically rebuilds the driver when workers restart.
The original AscendC bitcode/tiling extensions must be available.

## Capture and ownership

Target capture includes embedding, every requested decoder, final norm and
vocabulary head. TP communication belongs inside this graph. MTP captures the
entire requested recurrent chain; row selection precedes its shared head.

The target cache has capacity 16 and FIFO eviction. Its shape key uses batch
size, sequence size, block count, mask type and token count, matching the
reference Golden cache. Target and MTP track current persistent KV/index-cache
addresses and layouts separately from graph layout. A compatible pool change
rebinds the existing Session, including a return to the capture-time pool;
it does not require recapture or copying pools into one another. The Session
drains prior work and consumers before updating addresses and retains the new
Tensor owners. MTP validates bindings across all steps before updating them.
Conflicting aliases or incompatible pool layouts are rejected. Under TP, all
ranks agree on graph reuse on every forward, even if only one rank's pool
changed; a different graph layout can create a separate entry after agreement.
Callback policy, static-fusion and provider selection
belong to the facade instance rather than creating parallel graph entries. The
default callback policy selects per captured graph; a callback override must
resolve to that graph's selected callback. Dump mode is
chosen when the graph is first captured, as in Golden's process-wide dump mode.
KV length values do not cause per-token recompilation. On a hit, request inputs
and batch metadata are copied into the captured buffers to preserve their
addresses. Persistent KV/index-cache pools use the current Session bindings
and are never copied by replay. Request-buffer layouts must remain compatible.
Replay owns a snapshot of input container structure and validates constants,
optional input presence and captured Tensor layouts before copying request
data. A change such as supplying `inputs_embeds` after capture with `None`
requires recapture and is rejected rather than silently ignored. An uncertain
native address update quarantines the Session and requires a process restart.

RuntimeContext binds and prepares parameters once. Consumed checkpoint tensors,
including the original combined KV-B, are released from the runtime dictionary.
Ordinary source entries are dropped as soon as their binding is prepared;
KV-B is dropped after both K and V derived tensors are ready.
GraphStorage allocates symbolic intermediates only after graph capture and
reuses a buffer only if all its old users precede the new producer in the DAG.
Public outputs and initialized constants are retained. Dump capture additionally
retains all intermediate allocations. Each workspace call declares independent
symbolic scratch; physical reuse across layers is allowed only when the tile
dependencies prove that every previous user has completed.

The driver currently binds external addresses rather than using blockrt's
Session allocator. GraphStorage supplies those addresses without changing the
logical tensor identities or inferring dependencies from reused addresses.
This is a model-side allocator, not a claim of identical Session optimization.
Native Session owners retain materialized buffers and GraphStorage. Storage is
released only after Session cleanup confirms completion. If completion is
unknown, GraphStorage and the symmetric heap remain quarantined until process
restart; repeated close calls cannot release them.

## Preparing dispatch binaries before inference

Each worker prepares the supported layouts after loading weights and before
accepting requests. The facades expose these APIs through `model.runtime`:

```python
runtime.prepare_forward_graph(prefill_ids, prefill_positions, info=prefill_info)
runtime.prepare_forward_graph(decode_ids, decode_positions, info=decode_info)
runtime.prepare_mtp_sequence(
    phase_info, phase_ids, phase_positions, phase_hidden, phase_indices, 1)
runtime.prepare_mtp_sequence(
    step_infos[0], draft_ids, draft_positions, target_hidden, draft_indices, 8,
    next_batch_infos=step_infos[1:])
runtime.freeze_dispatch()
```

Preparation calls `compile_ops` for the captured TA operators, then
`compile()` links the MK dispatch through custom calls.
Target and MTP use the same compiler entry, including normal first execution
when preparation is disabled. The runtime does not import test helpers.
`export_root` optionally selects the graph artifact root; `export_options`
accepts `"*"` defaults and per-operator compiler overrides.
Captures share the `ops` directory under `export_root`; matching operator
specializations are reused across processes. Their cache keys include source,
compiler options, target and toolchain. Dispatch identity also checks the
selected operator objects and runtime bitcode by content, so artifact paths
do not force recompilation.
Keep artifact directories available while using the runtime.

Graph preparation caches executable graphs, GraphStorage, communication
workspaces and native Sessions without launching the model or writing KV.
Inputs, batch metadata and KV pools are caller-owned; update the same captured
buffers in place before replay. Each TP rank looks up its graph locally and
submits the cached Session directly. The caller must request layouts in the
same order on every rank and invalidate the same graph caches before replacing
captured buffers or KV pools. Prebuild both prefill and the 1-token decode layout.
MTP preparation retains the runner used by phase/sequence inference.
One MTP step prepares hidden-only phase; multiple steps prepare greedy sequence.
Cache identity follows the Golden Python runtime: target batch size falls back
to `q_seq_len.numel()` when `batch_size` is absent. MTP keys contain sampled
batch size, input token count, step/layer counts, a zero first-batch hash,
the number of supplied later batches, and the logits flag. Neither tensor
addresses nor batch metadata signatures enter MTP keys, on TP1 or TP8.
Changing a captured binding/layout outside these fields requires caller-side
cache invalidation; it does not transparently rebind a cached Session.
Hidden-only one-step MTP allocates its draft placeholder but no later-step
sampling indices, matching Golden.
Different layouts may share a binary, but the three dispatch programs remain
separate. Their first inference replays the prepared Session directly.
`prepare_forward()` remains a compile-only API: it captures a disposable graph
without allocating GraphStorage, communication workspaces or a Session.

`freeze_dispatch()` loads the host driver and prohibits further preparation or
dispatch compilation. A missing dispatch binary raises `DispatchNotPreparedError`
before compiling the dispatch kernel. Route unsupported layouts to a prepared variant or
prepare them on the next startup. Graph eviction and `clear_graph_cache()` do
not clear the binary cache or lift this restriction. Keep compilation settings
fixed while serving.

The Golden pipeline prepares/freezes by default (`--no-precompile-dispatch`
disables it). SGLang must call these APIs for its target/MTP runtimes during
worker startup; the pipeline flag does not configure SGLang or control its
other components' compilation.

## Remaining acceptance

Host tests verify contracts, graph ownership and provider selection. Device
precision and memory peaks require NPU acceptance. The runtime defaults to
automatic callback selection and `static_fusion=False`. With EP=1, GLM uses a
fused down projection and routing reduction by default. Selecting a separate
down or routing operator in TD keeps that path split unless a fused provider
is explicitly selected. Set `op_backends={"grouped_matmul_finalize_ub": "td"}`
to select the TD fusion. The default AscendC provider uses the same graph
entry point. Both write the intermediate projection only when tensor dumping
is enabled. Set `MK_GLM52_FUSED_DOWN_FINALIZE=0` to disable fusion.

The TD fused operator is compiled once per target. At launch it reads the packed
tiling arguments, derives the token count from `m / topk`, and selects the 128-,
256- or 512-column kernel variant. Its token/column workers can consume results
from all expert lanes, so these graphs use `libdefault_callback.so`.

Target and MTP captures select callbacks independently. Compatible expert
chains register their init-routing, up and down op IDs and can select
`libskip_inactive_callback.so`. The framework derives the expert
count, actual lane count and up-to-down offset (1 for fused compute, 2 for
separate SwiGLU), builds matching-lane dependencies, and uses that same graph
for storage planning. Skip graphs retain capture-order dispatch IDs because the
callback addresses down as `up + skip_steps`. The driver validates the chain,
binds compact active-list addresses, and serializes Golden's `SkipInactiveCtx`
wire layout. Graphs without MoE use ordinary full-tile dispatch, even when the
model config declares routed experts. Every launch rebuilds addresses and clears
completion counts for replay.

The callback is resolved under `MEGA_KERNEL_HOME`; use
`RuntimePlan(callback="libdefault_callback.so")` to explicitly select ordinary
full-tile dispatch. As in BlockRT, capturing either GateUp/SwiGLU UB or
Down/Finalize UB selects the default callback for the entire graph, including
mixed TD and AscendC graphs. This overrides an explicit callback request and
resets the expert count, skip steps and lane count to 0, 0 and 1 before tile
dependencies and storage are planned. Static fusion in TD still uses a callback.
Skip dispatch supports native AscendC expert-lane chains and the TD fused
`grouped_matmul_w4a8_swiglu_quant`, with either AscendC or TD grouped W4A8 down.
Native AscendC and TD fused/down projections use
`min(routed_rows, num_experts, 32)` lanes, matching Golden; each lane owns
complete experts at compact active ordinals `lane_id + k * lane_count`.
The skip callback requires one lane count across its registered expert chains.
Fused extend with automatic callback selection uses skip dispatch only for
compatible dynamic graphs. Mixed lane counts, no registered expert chains (as
with the default UB path), or static fusion use the ordinary callback. An
explicit callback choice for expert-lane chains is validated against the graph.
Other TD chains still require the ordinary callback. Static launch-plan fusion
cannot absorb routing or expert ops required by the skip callback.
Driver source and callback
headers participate in its JIT cache key, so this change rebuilds the host
extension on first use; it does not replace the runtime's callback `.so`.

MTP calls equal, zeros_like, select, concat, index/index_3d, argmax and scalar
scatter through their typed builder APIs. TD index_3d selects the leading axis
with the one-index kernel; AscendC index_3d remains the reference provider.
Argmax does not receive the model facade's scratch pointer. BF16 index returns
the written output for row selection; only INT32 index has the distinct
selected and incremented outputs. AscendC BF16 zeros_like preserves the logical
2-D shape and row tiling. Its native tiler counts INT32 words internally (an
even BF16 row width is required), with no view flattening or numerical conversion.
Equal requires INT32 positions and index data must be BF16 or INT32; INT64
positions/data are rejected rather than silently narrowed or reinterpreted.

TP MoE gate/up follows the reference loader's contiguous slice of the combined
output axis. This differs from independently slicing both halves. Validate
rank-local effective weights before interpreting a TP numerical difference.
