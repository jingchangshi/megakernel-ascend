# Repo-local device sources (Megakernel.cpp, MegakernelExtra.cpp, ...) are
# globbed. Structural AscendC op sources live in 3rdparty/ascendc-ops/
# -- the pipeline is bitcode-only, and flags must match exactly
# (--cce-auto-sync=off, --cce-generic-addrspace=off, mix, arch,
# -disable-llvm-optzns), which is why sources are recompiled here instead
# of reusing external build products.

# Prebuilt-bitcode route: link external .bc at the merge stage (llvm-link).
# llvm-link is an IR linker -- it reads bitcode only; a prebuilt .o (machine
# code) cannot be linked anywhere in this pipeline. The external build must
# produce .bc with the SAME ccec and compatible flags (arch, mix setting,
# --cce-generic-addrspace=off, ideally --cce-auto-sync=off) -- copy the
# flag set from compile_single_cpp_to_bc in ../CMakeLists.txt.
#
# Drop the files into EXTRA_DEVICE_BITCODE_DIR following the standard naming
# <stem>.<variant>.<arch>.bc (e.g. add.mix.aiv.c310.bc); each file is merged
# into the matching variant group. Only the variants that exist are merged
# (e.g. a vector-side op only needs .mix.aiv.c310).
set(EXTRA_DEVICE_BITCODE_DIR "" CACHE PATH "Directory of prebuilt per-variant .bc merged into megakernel_op (naming: <stem>.<variant>.<arch>.bc)")
if(NOT EXTRA_DEVICE_BITCODE_DIR AND DEFINED ENV{EXTRA_DEVICE_BITCODE_DIR})
    set(EXTRA_DEVICE_BITCODE_DIR "$ENV{EXTRA_DEVICE_BITCODE_DIR}"
        CACHE PATH "Directory of prebuilt per-variant .bc merged into megakernel_op (naming: <stem>.<variant>.<arch>.bc)" FORCE)
endif()

file(GLOB _megakernel_local_cpps "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
if(NOT TRITON_ENABLE_ASCENDC_OPS)
    # The wrappers reference the bundles' *_impl symbols; without the op
    # sources in the merge set the final -static link would fail on them.
    list(REMOVE_ITEM _megakernel_local_cpps
         "${CMAKE_CURRENT_SOURCE_DIR}/MegakernelExtra.cpp")
endif()

# AscendC op library under 3rdparty/ascendc-ops/ -- the shmem pattern:
# third-party device code compiled into the Template bitcode. One directory
# per op, following the AscendC op development layout:
#
#   3rdparty/ascendc-ops/<op>/register/op_kernel/<op>.cpp (+ headers)
#       the device TU -- the ONLY thing compiled into bitcode
#   3rdparty/ascendc-ops/<op>/register/op_host/*.h
#       tiling structs -- host/device shared ABI, needed by the device
#       include chain ("../op_host/..." from op_kernel/), but never compiled
#       as a TU by this build
#   3rdparty/ascendc-ops/<op>/register/register_<op>.cpp and any op_host
#   host-side .cpp
#       host-side registration/tiling logic -- NOT part of the bitcode
#
# Opt-in, kind-split manifests: only the listed ops are compiled in, each
# kind on its halves only. 
# MegakernelExtra.cpp guards its wrappers with ccec's arch-agnostic
# macros __DAV_VEC__ / __DAV_CUBE__ / __CCE_AICORE_ENABLE_MIX__.
set(_ascendc_vec_ops
    add
    add_rms_norm
    abs
    rms_norm
    gather_v2
    layer_norm_v4_a5
    dynamic_quant_v2
    scatter_update
    swiglu
    indexer_rope
    dynamic_mx_quant
    swiglu_group_quant
    moe_gating_topk
    moe_sort_expertidx_and_token_count
    moe_init_routing_v3
    rms_norm_dynamic_mxfp8
    rms_norm_rope_scatter
    moe_finalize_routing_v2
    all_gather
    all_reduce
    # MTP op set: index hosts index+index_3d (one kernel), concat_D hosts
    # concat_D_2d/_3d (one kernel).
    equal
    zeros_like
    select_v2
    concat_D
    index
    arg_max_v2
    scatter_update_scalar
)
set(_ascendc_cube_ops
    matmulA5
    matmulA5_fp8_2d
    matmul_mxfp8
    matmul_transpose
)
set(_ascendc_mix_ops
    grouped_matmul_w4a8
    kv_quant_sparse_flash_attention
    matmul_rope
    quant_lightning_indexer
)
if(NOT TRITON_ENABLE_ASCENDC_OPS)
    set(_ascendc_vec_ops "")
    set(_ascendc_cube_ops "")
    set(_ascendc_mix_ops "")
endif()
function(_ascendc_op_cpps manifest_var out_var)
    set(_out)
    foreach(_op ${${manifest_var}})
        set(_cpp "${PROJECT_SOURCE_DIR}/3rdparty/ascendc-ops/${_op}/register/op_kernel/${_op}.cpp")
        if(NOT EXISTS "${_cpp}")
            message(FATAL_ERROR "ascendc op '${_op}' is listed in ${manifest_var} but has no register/op_kernel/${_op}.cpp")
        endif()
        list(APPEND _out "${_cpp}")
    endforeach()
    set(${out_var} ${_out} PARENT_SCOPE)
endfunction()
_ascendc_op_cpps(_ascendc_vec_ops _vec_op_cpps)
_ascendc_op_cpps(_ascendc_cube_ops _cube_op_cpps)
_ascendc_op_cpps(_ascendc_mix_ops _mix_op_cpps)
message(STATUS "ascendc ops -> vec: ${_ascendc_vec_ops}")
message(STATUS "ascendc ops -> cube: ${_ascendc_cube_ops}")
message(STATUS "ascendc ops -> mix: ${_ascendc_mix_ops}")

# Kind-aware variant matrix (see the manifests above): Megakernel.cpp and
# friends compile everywhere; op bundles land only on their half(s).
# Compile matrix: Ascend910D (c310) only -- the target device; the backend
# links megakernel_op.{mix.aic,mix.aiv,aiv}.c310.bc. Ascend910B (c220) is
# deliberately NOT compiled: its asc impl generation (dav_c220, raw vadd
# intrinsics) rejects standard AscendC code's generic-to-__ubuf__ pointer
# flow (LocalTensor<T>::GetPhyAddr returns generic PrimType*) regardless of
# flags, with "the 1st parameter maybe need a type __ubuf__ <T> *"; the
# c310 impls (dav_m310/dav_l311 register-compute style) accept it. Revisit
# via the standard bisheng --asc-aicore-lang flow if 910B is ever needed.
compile_cpp_to_bc("aic" "Ascend910D" ${_megakernel_local_cpps} ${_cube_op_cpps})
compile_cpp_to_bc("aiv" "Ascend910D" ${_megakernel_local_cpps} ${_vec_op_cpps})
compile_cpp_to_bc("mix_aiv" "Ascend910D" ${_megakernel_local_cpps} ${_vec_op_cpps} ${_mix_op_cpps})
compile_cpp_to_bc("mix_aic" "Ascend910D" ${_megakernel_local_cpps} ${_cube_op_cpps} ${_mix_op_cpps})

# Merge every cpp's bitcode (Megakernel.cpp + MegakernelExtra.cpp + any cpp
# added here later) into megakernel_op.*.bc per variant, mirroring bishengir's
# own Template lib build. Raw per-cpp bitcode is removed after merging
# (upstream behavior). Prebuilt external .bc (EXTRA_DEVICE_BITCODE_DIR) is
# copied in first so the merge globs pick it up with the same naming scheme.
if (EXTRA_DEVICE_BITCODE_DIR)
    file(GLOB _extra_prebuilt_bcs "${EXTRA_DEVICE_BITCODE_DIR}/*.bc")
    if (_extra_prebuilt_bcs)
        message("-- merging prebuilt bitcode: ${_extra_prebuilt_bcs}")
        file(COPY ${_extra_prebuilt_bcs} DESTINATION "${CMAKE_CURRENT_BINARY_DIR}")
    endif()
endif()
link_all_to_meta_op()

set(_td_lib_dir "${PROJECT_SOURCE_DIR}/3rdparty/triton-ascend/third_party/ascend/backend/lib")
# Ship the c310 matrix (see compile matrix note above); compiler.py links the
# mix halves plus plain aiv.
file(COPY "${CMAKE_BINARY_DIR}/lib/megakernel_op.aic.c310.bc" DESTINATION "${_td_lib_dir}")
file(COPY "${CMAKE_BINARY_DIR}/lib/megakernel_op.aiv.c310.bc" DESTINATION "${_td_lib_dir}")
file(COPY "${CMAKE_BINARY_DIR}/lib/megakernel_op.mix.aic.c310.bc" DESTINATION "${_td_lib_dir}")
file(COPY "${CMAKE_BINARY_DIR}/lib/megakernel_op.mix.aiv.c310.bc" DESTINATION "${_td_lib_dir}")
