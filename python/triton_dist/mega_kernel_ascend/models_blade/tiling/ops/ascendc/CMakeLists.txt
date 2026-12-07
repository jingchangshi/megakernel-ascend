cmake_minimum_required(VERSION 3.12)

find_package(
  Python3
  COMPONENTS Interpreter Development.Module
  REQUIRED)
find_program(PYTHON_EXECUTABLE NAMES python3 python)

find_package(pybind11 REQUIRED HINTS "${Python3_SITELIB}")

string(REGEX REPLACE "/python/triton_dist/mega_kernel_ascend/models_blade/tiling/ops/ascendc$" ""
    _td_repo_root "${CMAKE_CURRENT_SOURCE_DIR}")
if("${_td_repo_root}" STREQUAL "${CMAKE_CURRENT_SOURCE_DIR}")
    message(FATAL_ERROR "could not derive repo root from ${CMAKE_CURRENT_SOURCE_DIR}")
endif()

set(_ascendc_tiling_ops
    add
    add_rms_norm
    # GLM5.2 forward set (docs/glm5.2_ops.md), wave 1: vector-side ops.
    # Entry names are per-DIR; dirs hosting several MK ops register them all
    # in the single _glue_ops.cpp.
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
    moe_dispatch
    moe_combine
    moe_metadata_exchange
    # Cube/mix ops: matmul family (cube) + fused/attention (mix)
    matmul_mxfp8
    matmulA5_fp8
    matmulA5
    matmulA5_fp8_2d
    matmul_transpose
    grouped_matmul_w4a8
    matmul_rope
    kv_quant_sparse_flash_attention
    quant_lightning_indexer
    # MTP op set: the index bundle registers index+index_3d in one glue
    # section; concat_D registers concat_d_2d (the MTP wiring).
    equal
    zeros_like
    select_v2
    concat_D
    index
    arg_max_v2
    scatter_update_scalar
)

# Platform define DERIVED, not configured: the tiling ABI must match the
# device objects, and lib/Template/CMakeLists.txt bakes ENABLE_PLATFORM_A5
# unconditionally
set(ASCENDC_TILING_PLATFORM_DEFINE "ENABLE_PLATFORM_A5")

message(STATUS "ascendc host tiling ext: ${_ascendc_tiling_ops} -> megakernel_ascendc_tiling (${ASCENDC_TILING_PLATFORM_DEFINE})")

# Collect pristine register sources and include dirs; a listed op without
# a register source fails loudly (typo / wrong layout). TD-side glue is
# one TU per op under glue/ (td_<op>.cpp + td_module.cpp + shared
# td_glue.h): cross-op macro/struct hygiene is scoped to each TU, and
# only link-level renames (e.g. clampToSupportedTN) remain. Bundle
# headers are included ascendc-ops-root-relative
# ("abs/register/op_host/x.h") -- unique across bundles, unlike the bare
# "op_host/x.h" spelling
# (add_rms_norm and rms_norm both ship op_host/rms_norm_tiling_data.h).
set(_ext_sources)
set(_per_op_include_dirs
    "${CMAKE_CURRENT_SOURCE_DIR}/compat"
    "${_td_repo_root}/3rdparty/ascendc-ops"
    # Vendored blade headers (mk_sync.h, logger.h etc.): host-side register
    # sources (e.g. swiglu_forward_tiling.cpp) include them.
    "${_td_repo_root}/python/triton_dist/mega_kernel_ascend/models_blade/include")
# Directories whose tiling funcs are static (internal linkage): their
# section of _glue_ops.cpp embeds the register source itself, so the
# register TU is NOT compiled separately (a separate copy would leave the static funcs
# unreachable to the glue).
set(_ascendc_tiling_embedded_ops
    matmul_mxfp8
    matmulA5_fp8
    matmulA5
    matmulA5_fp8_2d
)

foreach(_op ${_ascendc_tiling_ops})
    set(_reg "${_td_repo_root}/3rdparty/ascendc-ops/${_op}/register")
    if(NOT EXISTS "${_reg}/register_${_op}.cpp")
        message(FATAL_ERROR "ascendc tiling op '${_op}': no ${_reg}/register_${_op}.cpp"
            " -- drop the bundle into 3rdparty/ascendc-ops/${_op}/register/ first")
    endif()
    if(NOT _op IN_LIST _ascendc_tiling_embedded_ops)
        list(APPEND _ext_sources "${_reg}/register_${_op}.cpp")
    endif()
    # Host-side tiling implementations that live outside the register TU
    # (same glob as the vendor mk_add_operator; excludes torch_register/
    # op_api sources, which are not part of this ext).
    file(GLOB _op_host_tiling_cpps "${_reg}/op_host/*tiling*.cpp")
    list(APPEND _ext_sources ${_op_host_tiling_cpps})
    list(APPEND _per_op_include_dirs "${_reg}")
endforeach()

# _glue_ops.cpp registers every op; a missing td_register_<op> entry
# fails loudly at runtime (the loader lists available entries).
#
# The ext links the REAL CANN runtime: moe_finalize_routing_v2's tiling
# queries aclrtGetDevice/aclrtGetDeviceInfo for the AI core count, so
# <acl/acl.h> and libascendcl are hard build requirements (build machine
# always has a toolkit), as is ge_error_codes.h from the toolkit's graph
# includes (values verified: GRAPH_FAILED=0xFFFFFFFF, GRAPH_SUCCESS=0).
# The remaining stubs under compat/ are for headers the toolkit does NOT
# ship (tiling/platform/platform_ascendc.h) or that belong to the blade
# tree, which the ext deliberately does not depend on (logger.h,
# megakernel.h).
find_path(ASCENDC_TILING_CANN_INCLUDE acl/acl.h
    HINTS "$ENV{ASCEND_TOOLKIT_HOME}/include"
          "$ENV{ASCEND_TOOLKIT_HOME}/acllib/include")
if(NOT ASCENDC_TILING_CANN_INCLUDE)
    message(FATAL_ERROR "acl/acl.h not found -- the ascendc tiling ext "
        "links ascendcl; set ASCEND_TOOLKIT_HOME")
endif()
find_library(ASCENDC_TILING_ASCENDCL ascendcl
    HINTS "$ENV{ASCEND_TOOLKIT_HOME}/runtime/lib64"
          "$ENV{ASCEND_TOOLKIT_HOME}/runtime/lib"
          "$ENV{ASCEND_TOOLKIT_HOME}/lib64")
if(NOT ASCENDC_TILING_ASCENDCL)
    message(FATAL_ERROR "libascendcl not found -- the ascendc tiling ext "
        "links ascendcl; set ASCEND_TOOLKIT_HOME")
endif()
list(APPEND _per_op_include_dirs "${ASCENDC_TILING_CANN_INCLUDE}")
find_path(ASCENDC_TILING_GE_INCLUDE ge_error_codes.h
    HINTS "${ASCENDC_TILING_CANN_INCLUDE}/graph"
          "$ENV{ASCEND_TOOLKIT_HOME}/include/graph")
if(NOT ASCENDC_TILING_GE_INCLUDE)
    message(FATAL_ERROR "ge_error_codes.h not found (the ascendc tiling "
        "ext needs the toolkit graph includes)")
endif()
list(APPEND _per_op_include_dirs "${ASCENDC_TILING_GE_INCLUDE}")
find_path(ASCENDC_TILING_ASC_INCLUDE tiling/platform/platform_ascendc.h
    HINTS "$ENV{ASCEND_TOOLKIT_HOME}/asc/include"
          "${ASCENDC_TILING_CANN_INCLUDE}/../asc/include")
if(NOT ASCENDC_TILING_ASC_INCLUDE)
    message(FATAL_ERROR "tiling/platform/platform_ascendc.h not found "
        "(the ascendc tiling ext needs the toolkit asc includes)")
endif()
list(APPEND _per_op_include_dirs "${ASCENDC_TILING_ASC_INCLUDE}")
message(STATUS "ascendc tiling ext: linking ascendcl at "
    "${ASCENDC_TILING_ASCENDCL}")

file(GLOB _td_glue_tds "${CMAKE_CURRENT_SOURCE_DIR}/glue/td_*.cpp")
list(SORT _td_glue_tds)
pybind11_add_module(megakernel_ascendc_tiling
    ${_td_glue_tds}
    ${_ext_sources})
# Include order: per-op dirs first (compat shim, each register dir for
# register_<op>.h), then the shared TD fallbacks (models_blade/include for
# OpGraph.h, this dir for OpTiling.h/binding_helpers.h, repo include/).
target_include_directories(megakernel_ascendc_tiling PRIVATE
    ${_per_op_include_dirs}
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../include"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_td_repo_root}/include")
target_link_libraries(megakernel_ascendc_tiling PRIVATE
    Python3::Module pybind11::headers ${ASCENDC_TILING_ASCENDCL})
# The external register sources are pristine third-party code: no warning
# policing (root sets -Werror globally).
target_compile_options(megakernel_ascendc_tiling PRIVATE -w)
if(NOT ASCENDC_TILING_PLATFORM_DEFINE STREQUAL "")
    target_compile_definitions(megakernel_ascendc_tiling PRIVATE
        ${ASCENDC_TILING_PLATFORM_DEFINE})
endif()
# Deliver inside the package tree (see header comment); overrides the
# global CMAKE_LIBRARY_OUTPUT_DIRECTORY (triton/_C staging) -- this module
# is not linked into libtriton. _prebuilt/ is routinely wiped (rm -rf) when
# cleaning stale artifacts; recreate it on every build so the link never
# fails with "cannot open output file" after a manual wipe.
file(MAKE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/_prebuilt")
add_custom_target(ascendc_tiling_prebuilt_dir
    COMMAND "${CMAKE_COMMAND}" -E make_directory
            "${CMAKE_CURRENT_SOURCE_DIR}/_prebuilt")
add_dependencies(megakernel_ascendc_tiling ascendc_tiling_prebuilt_dir)
set_target_properties(megakernel_ascendc_tiling PROPERTIES
    PREFIX ""
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/_prebuilt")
