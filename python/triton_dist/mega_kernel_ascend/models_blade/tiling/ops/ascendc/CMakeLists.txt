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
)

# Platform define baked into the prebuilt exts (same convention as
# driver.py MegaKernelUtils): ENABLE_PLATFORM_A3 = 910 family (incl.
# Ascend910D/c310, the device matrix target), ENABLE_PLATFORM_A5 =
# 950/958. Baked at configure time; flipping it requires reconfiguring +
# rebuilding.
set(ASCENDC_TILING_PLATFORM_DEFINE "ENABLE_PLATFORM_A3" CACHE STRING
    "Platform define for the tiling ext: ENABLE_PLATFORM_A3 (910 family) / ENABLE_PLATFORM_A5 (950/958); empty for none")

message(STATUS "ascendc host tiling ext: ${_ascendc_tiling_ops} -> megakernel_ascendc_tiling (${ASCENDC_TILING_PLATFORM_DEFINE})")

# Collect per-op sources (pristine register source + TD glue) and include
# dirs; a listed op without them fails loudly (typo / wrong layout).
set(_ext_sources)
set(_per_op_include_dirs "${CMAKE_CURRENT_SOURCE_DIR}/compat")
foreach(_op ${_ascendc_tiling_ops})
    set(_reg "${_td_repo_root}/3rdparty/ascendc-ops/${_op}/register")
    if(NOT EXISTS "${_reg}/register_${_op}.cpp")
        message(FATAL_ERROR "ascendc tiling op '${_op}': no ${_reg}/register_${_op}.cpp"
            " -- drop the bundle into 3rdparty/ascendc-ops/${_op}/register/ first")
    endif()
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/_glue_${_op}.cpp")
        message(FATAL_ERROR "ascendc tiling op '${_op}': no ${CMAKE_CURRENT_SOURCE_DIR}/_glue_${_op}.cpp"
            " -- write the TD-side glue (td_register_${_op}, see _glue_add.cpp for the pattern)")
    endif()
    list(APPEND _ext_sources
        "${_reg}/register_${_op}.cpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/_glue_${_op}.cpp")
    list(APPEND _per_op_include_dirs "${_reg}")
endforeach()

# _glue_main.cpp (static, hand-edited) is the master TU: the single
# PYBIND11_MODULE binds the framework types once and calls each op's
# td_register_<op>(). Adding an op = manifest line above + two lines in
# _glue_main.cpp + the op's _glue_<op>.cpp; a forgotten line fails loudly
# at runtime (loader lists available entries).
pybind11_add_module(megakernel_ascendc_tiling
    "${CMAKE_CURRENT_SOURCE_DIR}/_glue_main.cpp"
    ${_ext_sources})
# Include order: per-op dirs first (compat shim, each register dir for
# register_<op>.h), then the shared TD fallbacks (models_blade/include for
# OpGraph.h, this dir for OpTiling.h/binding_helpers.h, repo include/).
target_include_directories(megakernel_ascendc_tiling PRIVATE
    ${_per_op_include_dirs}
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../include"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${_td_repo_root}/include")
target_link_libraries(megakernel_ascendc_tiling PRIVATE Python3::Module pybind11::headers)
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
