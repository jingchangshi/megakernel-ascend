SHELL := /bin/bash
.DEFAULT_GOAL := all

.PHONY: all ascendc glm

TP_SIZE ?= 1

MEGAKERNEL_ROOT ?= $(abspath ../megakernel)
MEGAKERNEL_OUT ?= $(MEGAKERNEL_ROOT)/output
MEGAKERNEL_PY ?= $(MEGAKERNEL_ROOT)/python

MK_ENV = TRITON_ALWAYS_COMPILE=1 MEGA_KERNEL_HOME=$(MEGAKERNEL_OUT) LD_LIBRARY_PATH=$(MEGAKERNEL_ROOT):$(MEGAKERNEL_OUT):$(MEGAKERNEL_OUT)/lib:$$LD_LIBRARY_PATH PYTHONPATH=$(MEGAKERNEL_PY):$(MEGAKERNEL_OUT)/lib:$$PYTHONPATH

ascendc_vec := add add_rms_norm abs rms_norm gather_v2 layer_norm_v4_a5 scatter_update equal zeros_like select_v2 concat_d index index_3d arg_max_v2 scatter_update_scalar
ascendc_swiglu := swiglu_forward_2d dynamic_quant_v2 swiglu_group_quant
ascendc_moe := moe_gating_topk moe_sort_expertidx_and_token_count moe_init_routing_v3 moe_finalize_routing_v2 rms_norm_dynamic_mxfp8 rms_norm_rope_scatter

td_ops := add add_rms_norm abs rms_norm gather_v2 layer_norm_v4 scatter_update swiglu dynamic_quant_v2 swiglu_group_quant rms_norm_dynamic_mxfp8 rms_norm_rope_scatter moe_finalize_routing_v2 moe_init_routing_v3 quant_lightning_indexer moe_sort_expertidx_and_token_count

all: test_add_1d test_add_blade test_ascendc_add test_ascendc_add_rms_norm test_matmul
ascendc: $(foreach op,$(ascendc_vec) $(ascendc_swiglu) $(ascendc_moe) cube_mix,test_ascendc_$(op))
glm: $(foreach op,$(td_ops),test_glm_$(op))

test_%: python/triton_dist/mega_kernel_ascend/test/ops/test_%.py
	$(MK_ENV) python3 $<

test_add_1d: python/triton_dist/mega_kernel_ascend/test/ops/test_add_blade_1d.py
	TRITON_CACHE_DIR=./add $(MK_ENV) python3 $<

test_abs: python/triton_dist/mega_kernel_ascend/test/ops/test_abs_blade.py
	$(MK_ENV) python3 $<

test_tiling: python/triton_dist/mega_kernel_ascend/test/ops/test_tiling_dispatch.py python/triton_dist/mega_kernel_ascend/test/ops/test_tiling_framework_completeness.py
	$(MK_ENV) python3 $<
	$(MK_ENV) python3 $(word 2,$^)

test_ascendc_add_tiling: python/triton_dist/mega_kernel_ascend/test/ops/test_add_tiling_cpp.py
	$(MK_ENV) python3 $<

test_moe_sort_expertidx_and_token_count: python/triton_dist/mega_kernel_ascend/test/ops/test_moe_sort_expertidx_and_token_count_blade.py
	$(MK_ENV) python3 $<

test_ascendc_%: python/triton_dist/mega_kernel_ascend/test/ops/test_ascendc_%.py
	$(MK_ENV) TRITON_ALL_BLOCKS_PARALLEL=0 python3 $<

test_two_matmul: python/triton_dist/mega_kernel_ascend/test/ops/test_two_matmul.py
	$(MK_ENV) python3 $< -p 950

test_matmul: python/triton_dist/mega_kernel_ascend/test/ops/test_matmul_blade.py
	$(MK_ENV) python3 $<

test_matmul_tile: python/triton_dist/mega_kernel_ascend/test/ops/test_matmul_tile_blade.py
	$(MK_ENV) python3 $<

test_lmhead: python/triton_dist/mega_kernel_ascend/test/ops/test_lmhead_opgraph.py
	$(MK_ENV) TRITON_ALL_BLOCKS_PARALLEL=0 python3 $< --device=npu

test_rope: python/triton_dist/mega_kernel_ascend/test/ops/test_matmul_rope_blade.py
	$(MK_ENV) TRITON_ALL_BLOCKS_PARALLEL=0 python3 $<

test_host: python/triton_dist/mega_kernel_ascend/test/host
	$(MK_ENV) python3 -m unittest discover -s $< -p "test_*.py" -v

test_glm: python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py
	$(MK_ENV) python3 $< --layers 7 --tokens 8 --seed 1 --tp-size ${TP_SIZE} --runtime-home $(MEGAKERNEL_ROOT) --device-id 0

test_glm_%: python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py
	$(MK_ENV) python3 $< --layers 5 --tokens 8 --seed 1 --tp-size ${TP_SIZE} --runtime-home $(MEGAKERNEL_ROOT) --device-id 0 --td $*

test_glm_td: python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py
	$(MK_ENV) python3 $< --layers 5 --tokens 8 --seed 1 --tp-size ${TP_SIZE} --runtime-home $(MEGAKERNEL_ROOT) --device-id 0 $(td_ops:%=--td %)

test_glm_mtp: python/triton_dist/mega_kernel_ascend/test/models/test_glm5_2_golden_pipeline.py
	$(MK_ENV) python3 $< --layers 5 --tokens 25 --seed 1 --tp-size ${TP_SIZE} --mtp-steps 8 --decode-steps 50 --runtime-home $(MEGAKERNEL_ROOT) --device-id 0 --td rms_norm
