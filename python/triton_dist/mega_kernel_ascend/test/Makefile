SHELL := /bin/bash
.DEFAULT_GOAL := all

.PHONY: all ci test_glm_td test_glm_mtp_td test_glm_logical_tp8_td test_ops test_host
# The CI recipes share one device, even when make is invoked with -j.
ifneq ($(filter ci,$(MAKECMDGOALS)),)
.NOTPARALLEL:
endif
ci: test_host test_glm_td test_glm_mtp_td test_glm_logical_tp8_td test_glm_decentralized_td

TP_SIZE ?= 1
LAYERS ?= 16
TOKENS ?= 16
DECODE_STEPS ?= 0
DEVICE_ID ?= 0
GOLDEN_ROOT ?=

MEGAKERNEL_ROOT ?= $(abspath ../megakernel)
MEGAKERNEL_OUT ?= $(MEGAKERNEL_ROOT)/output
MEGAKERNEL_PY ?= $(MEGAKERNEL_ROOT)/python
GOLDEN_ROOT_ARG = $(if $(strip $(GOLDEN_ROOT)),--golden-root "$(GOLDEN_ROOT)")

# Map out-of-range DEVICE_ID into visible devices when ASCEND_RT_VISIBLE_DEVICES is set.
_COMMA := ,
_VISIBLE_COUNT := $(words $(subst $(_COMMA), ,$(ASCEND_RT_VISIBLE_DEVICES)))
ifneq ($(_VISIBLE_COUNT),0)
EFFECTIVE_DEVICE_ID := $(shell echo $$(( $(DEVICE_ID) % $(_VISIBLE_COUNT) )))
ifneq ($(EFFECTIVE_DEVICE_ID),$(strip $(DEVICE_ID)))
$(warning DEVICE_ID=$(DEVICE_ID) remapped to $(EFFECTIVE_DEVICE_ID) for ASCEND_RT_VISIBLE_DEVICES=$(ASCEND_RT_VISIBLE_DEVICES) ($(_VISIBLE_COUNT) devices))
endif
else
EFFECTIVE_DEVICE_ID := $(DEVICE_ID)
endif

MK_ENV = TRITON_ALWAYS_COMPILE=1 MEGA_KERNEL_HOME=$(MEGAKERNEL_OUT) LD_LIBRARY_PATH=$(MEGAKERNEL_ROOT):$(MEGAKERNEL_OUT):$(MEGAKERNEL_OUT)/lib:$$LD_LIBRARY_PATH PYTHONPATH=$(MEGAKERNEL_PY):$(MEGAKERNEL_OUT)/lib:$$PYTHONPATH DEVICE_ID=$(EFFECTIVE_DEVICE_ID)

# Supported op names (reference only; no longer maintained as list variables).
# Use `make test_glm_<op>` or `make test_ascendc_<op>` for one op; the
# full TD runs use `--op-backends td` and do not enumerate ops here.
#
# TD vector: add add_rms_norm abs rms_norm gather_v2 layer_norm_v4
#            scatter_update arg_max_v2 dynamic_quant_v2 equal_scalar_1d
#            select_v2 concat_d swiglu_group_quant rms_norm_dynamic_mxfp8
#            rms_norm_rope_scatter dynamic_mx_quant indexer_rope
#            scatter_update_scalar index_rows index_3d zeros_like swiglu
# TD moe:    moe_gating_topk moe_sort_expertidx_and_token_count
#            moe_init_routing_v3 moe_finalize_routing_v2
# TD moe extra: quant_lightning_indexer kv_quant_sparse_flash_attention
# TD matmul: matmul matmul_colmajor matmul_lmhead matmul_mxfp8
#            matmul_mxfp8_colmajor matmul_f32_bf16 matmul_w4a8
#            matmul_rope matmul_transpose router_projection silu_mul_up
#            grouped_matmul_w4a8 grouped_matmul_gateup_swiglu_quant
# TD comm:   allreduce all_gather
# AscendC smoke: vector + moe + comm above, plus cube_mix

# ---------------------------------------------------------------------------
# GLM5.2 expert-parallel (EP) accuracy workflow.
# Blade generates reference outputs, TD runs the EP implementation, and
# compare_glm52.py checks final_hidden/logits. Stage outputs are manifest.json
# files so make only executes missing or outdated stages.
# ---------------------------------------------------------------------------
.PHONY: test_glm52_ep test_glm52_ep_blade test_glm52_ep_td test_glm52_ep_compare
EP_SIZE ?= 2
EP_CAPACITY ?= 6144
EP_ATOL ?= 0.05
EP_RTOL ?= 0.02
EP_MODEL_PATH ?= $(GLM52_MODEL_PATH)
EP_BLADE_DIR ?= runs/blade_ep$(EP_SIZE)_l$(LAYERS)_t$(TOKENS)_d$(DECODE_STEPS)_c$(EP_CAPACITY)_m$(if $(strip $(EP_MODEL_PATH)),$(notdir $(patsubst %/,%,$(EP_MODEL_PATH))),none)
EP_TD_DIR ?= runs/td_ep$(EP_SIZE)_l$(LAYERS)_t$(TOKENS)_d$(DECODE_STEPS)_c$(EP_CAPACITY)_m$(if $(strip $(EP_MODEL_PATH)),$(notdir $(patsubst %/,%,$(EP_MODEL_PATH))),none)
.PHONY: $(EP_TD_DIR)/comparison.json

# Preserve intermediate files for inspection/reuse.
.SECONDARY:

# Delete a failed output target so the next make invocation retries it.
.DELETE_ON_ERROR:

all: test_add_blade_1d test_add_blade test_ascendc_add test_ascendc_add_rms_norm test_matmul_blade \
     test_abs_blade test_tiling_dispatch test_tiling_framework_completeness \
     test_add_tiling_cpp test_moe_sort_expertidx_and_token_count_blade \
     test_two_matmul test_matmul_tile_blade test_lmhead_opgraph test_matmul_rope_blade

test_%: python/triton_dist/mega_kernel_ascend/test/ops/test_%.py
	$(MK_ENV) python3 $<

test_host: python/triton_dist/mega_kernel_ascend/test/host
	$(MK_ENV) TORCH_DEVICE_BACKEND_AUTOLOAD=0 ASCEND_RT_VISIBLE_DEVICES= python3 -m unittest discover -s $< -p "test_*.py" -v

test_ops:
	$(MK_ENV) python3 -m pytest python/triton_dist/mega_kernel_ascend/test/ops -sv

test_glm: python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py
	$(MK_ENV) python3 $< --layers $(LAYERS) --tokens $(TOKENS) --seed 1 --tp-size ${TP_SIZE} --runtime-home $(MEGAKERNEL_ROOT) --device-id $(EFFECTIVE_DEVICE_ID) $(GOLDEN_ROOT_ARG)

test_glm_%: python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py
	$(MK_ENV) python3 $< --layers $(LAYERS) --tokens $(TOKENS) --seed 1 --tp-size ${TP_SIZE} --runtime-home $(MEGAKERNEL_ROOT) --device-id $(EFFECTIVE_DEVICE_ID) $(GOLDEN_ROOT_ARG) --td $*

test_glm_td: python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py
	$(MK_ENV) python3 $< --layers $(LAYERS) --tokens $(TOKENS) --seed 1 --tp-size ${TP_SIZE} --runtime-home $(MEGAKERNEL_ROOT) --device-id $(EFFECTIVE_DEVICE_ID) $(GOLDEN_ROOT_ARG) --op-backends td

test_glm_mtp: python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py
	$(MK_ENV) python3 $< --layers $(LAYERS) --tokens $(TOKENS) --seed 1 --tp-size ${TP_SIZE} --mtp-steps 8 --decode-steps 50 --runtime-home $(MEGAKERNEL_ROOT) --device-id $(EFFECTIVE_DEVICE_ID) $(GOLDEN_ROOT_ARG) --td rms_norm

test_glm_mtp_%: python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py
	$(MK_ENV) python3 $< --layers $(LAYERS) --tokens $(TOKENS) --seed 1 --tp-size ${TP_SIZE} --mtp-steps 8 --decode-steps 50 --runtime-home $(MEGAKERNEL_ROOT) --device-id $(EFFECTIVE_DEVICE_ID) $(GOLDEN_ROOT_ARG) --td $*

test_glm_mtp_td: python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py
	$(MK_ENV) python3 $< --layers $(LAYERS) --tokens $(TOKENS) --seed 1 --tp-size ${TP_SIZE} --mtp-steps 8 --decode-steps 50 --runtime-home $(MEGAKERNEL_ROOT) --device-id $(EFFECTIVE_DEVICE_ID) $(GOLDEN_ROOT_ARG) --op-backends td

# Run one physical rank with TP8 model shapes. Six accepted tokens per round
# give 250 Verify rounds for the 1500-token output budget.
# Set GLM52_MODEL_PATH to reuse a checkpoint instead of generating weights.
test_glm_logical_tp8_td: python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py
	$(MK_ENV) python3 $< --full-model --tp-size 8 --disable-comm --device-id $(EFFECTIVE_DEVICE_ID) \
		--tokens 120 --kv-prefix-tokens 3500 --output-tokens 1500 --accept-length 6 \
		--mtp-steps 7 --capacity 6144 --verify-shaped-decode --mtp-fused-extend \
		--op-backends td --atol 0 --rtol 0 --memory-sample-seconds 0 --seed 1 \
		--runtime-home "$(MEGAKERNEL_ROOT)" $(GOLDEN_ROOT_ARG) \
		$(if $(strip $(GLM52_MODEL_PATH)),--model-path "$(GLM52_MODEL_PATH)",--random-layer-sharing)

# --- GLM5.2 EP reference, TD execution, and accuracy comparison targets ---

$(EP_BLADE_DIR)/manifest.json: python/triton_dist/mega_kernel_ascend/test/models/test_glm52_ep_blade.py
	@mkdir -p $(@D)
	@$(MK_ENV) MEGA_RUNTIME_HOME=$(MEGAKERNEL_ROOT) python3 -m torch.distributed.run --standalone --nproc-per-node=$(EP_SIZE) --max-restarts=0 \
	  python/triton_dist/mega_kernel_ascend/test/models/test_glm52_ep_blade.py \
	  --ep-size $(EP_SIZE) --layers $(LAYERS) --tokens $(TOKENS) \
	  --decode-steps $(DECODE_STEPS) --capacity $(EP_CAPACITY) --device-id 0 \
	  $(if $(strip $(EP_MODEL_PATH)),--model-path $(EP_MODEL_PATH),) \
	  --out-dir $(EP_BLADE_DIR) > $@.log 2>&1 || { status=$$?; tail -80 $@.log; exit $$status; }
	@echo "[LOG] $@.log"

$(EP_TD_DIR)/manifest.json: python/triton_dist/mega_kernel_ascend/test/models/test_glm52_ep.py $(EP_BLADE_DIR)/manifest.json
	@mkdir -p $(@D)
	@$(MK_ENV) python3 -m torch.distributed.run --standalone --nproc-per-node=$(EP_SIZE) --max-restarts=0 \
	  python/triton_dist/mega_kernel_ascend/test/models/test_glm52_ep.py \
	  --ep-size $(EP_SIZE) --layers $(LAYERS) --tokens $(TOKENS) \
	  --decode-steps $(DECODE_STEPS) --capacity $(EP_CAPACITY) --device-id 0 \
	  $(if $(strip $(EP_MODEL_PATH)),--model-path $(EP_MODEL_PATH),) \
	  --request $(EP_BLADE_DIR)/request.pt --out-dir $(EP_TD_DIR) > $@.log 2>&1 || { status=$$?; tail -80 $@.log; exit $$status; }
	@echo "[LOG] $@.log"

$(EP_TD_DIR)/comparison.json: python/triton_dist/mega_kernel_ascend/test/models/compare_glm52.py $(EP_BLADE_DIR)/manifest.json $(EP_TD_DIR)/manifest.json
	@mkdir -p $(@D)
	@$(MK_ENV) python3 python/triton_dist/mega_kernel_ascend/test/models/compare_glm52.py \
	  --blade $(EP_BLADE_DIR) --td $(EP_TD_DIR) \
	  --atol $(EP_ATOL) --rtol $(EP_RTOL) --report $@ > $@.log 2>&1 || { status=$$?; tail -80 $@.log; exit $$status; }
	@echo "[LOG] $@.log"

test_glm52_ep_blade: $(EP_BLADE_DIR)/manifest.json

test_glm52_ep_td: $(EP_TD_DIR)/manifest.json

test_glm52_ep_compare: $(EP_TD_DIR)/comparison.json

test_glm52_ep: $(EP_TD_DIR)/comparison.json
# Scheduler parity check. Both workers use the same cached BlockRT reference
# and compare final outputs and KV caches at each step; final scope avoids
# requiring a Dump build of the reference runtime.
.PHONY: test_glm_decentralized_td
test_glm_decentralized_td: python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py
	@set -e; for backend in aicpu decentralized; do \
		$(MK_ENV) python3 $< --runtime-home "$(MEGAKERNEL_ROOT)" \
			--layers 4 --tokens 8 --decode-steps 16 --seed 1 --tp-size $(TP_SIZE) \
			--device-id "$(EFFECTIVE_DEVICE_ID)" $(GOLDEN_ROOT_ARG) --op-backends td --execution-backend $$backend \
			--scope final --atol 0 --rtol 0 --no-precompile-dispatch --no-performance; \
	done
