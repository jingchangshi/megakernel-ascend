################################################################################
#
# Helper functions for compiling .cpp to bitcode via the bisheng (cce) compiler.
# Defined here so that all sibling subdirectories under lib/Template/ can use
# them without re-declaring.
#
# Ported from bishengir/lib/Template/CMakeLists.txt (compile_single_cpp_to_bc +
# compile_cpp_to_bc); the shmem include paths are kept (ops under
# 3rdparty/ascendc-ops may include shmem.h).
#
################################################################################

# Resolve BISHENG_TOOL / INCLUDE_PATH if bishengir's top-level CMakeLists.txt
# did not run in this project (i.e. when this file is processed by triton_dist).
# Anchor for the ascendc-ops entry neutralizer header (see the header for why).
set(_TEMPLATE_SOURCE_DIR ${CMAKE_CURRENT_LIST_DIR})
if(NOT BISHENG_TOOL)
    if(DEFINED ENV{BISHENG_TOOL})
        set(BISHENG_TOOL "$ENV{BISHENG_TOOL}")
    elseif(DEFINED ENV{ASCEND_HOME_PATH})
        set(BISHENG_TOOL "$ENV{ASCEND_HOME_PATH}/bin/bisheng")
    else()
        message(FATAL_ERROR "BISHENG_TOOL not set and ASCEND_HOME_PATH not in env. "
                            "Set ASCEND_HOME_PATH (e.g. /usr/local/Ascend/ascend-toolkit/latest) "
                            "or pass -DBISHENG_TOOL=/path/to/bisheng.")
    endif()
endif()
if(NOT EXISTS "${BISHENG_TOOL}")
    message(FATAL_ERROR "BISHENG_TOOL not found: ${BISHENG_TOOL}")
endif()

# llvm-link must come from the same toolchain as bisheng (bitcode version has to
# match); a system llvm-link may be built from an incompatible LLVM.
if(NOT LLVM_LINK_TOOL)
    get_filename_component(_bisheng_bin "${BISHENG_TOOL}" DIRECTORY)
    if(EXISTS "${_bisheng_bin}/llvm-link")
        set(LLVM_LINK_TOOL "${_bisheng_bin}/llvm-link")
    else()
        find_program(LLVM_LINK_TOOL llvm-link)
    endif()
endif()
if(NOT LLVM_LINK_TOOL)
    message(FATAL_ERROR "llvm-link not found next to ${BISHENG_TOOL} nor on PATH.")
endif()

if(NOT DEFINED INCLUDE_PATH)
    set(INCLUDE_PATH "${PROJECT_SOURCE_DIR}/3rdparty/triton-ascend/third_party/ascend/AscendNPU-IR/bishengir/lib/Template/include")
endif()

# Extra include dir for out-of-tree device sources globbed into
# lib/Template/Megakernel (e.g. the AscendC add example via a symlink): its
# headers live outside this tree, e.g. the complete-code location's
# register/ dir (so that add.h's "../op_host/add_tiling.h" resolves).
set(EXTRA_INCLUDE_PATH "" CACHE PATH "Extra -I for Template bitcode compiles")

# Give a fourth argument to emit a native device object at that path.
function(compile_device_source cpp_with_path core_type platform_type)
    get_filename_component(cpp_name "${cpp_with_path}" NAME)

    set(bisheng_args "-O2")
    # kernel_utils_macros.h (pulled in via kernel_operator.h) DEFINES
    # g_tilingKey at file scope ([[workgroup_local]] __gm__ global). The
    # standard AscendC flow never merges TUs (one op per binary), but our
    # llvm-link merge does -> "symbol multiply defined". Rename per TU:
    # TILING_KEY_VAR / TILING_KEY_IS expand consistently within the TU, and
    # every TU keeps its own (uniquely named) definition.
    string(REGEX REPLACE ".cpp" "" cpp_stem "${cpp_name}")
    list(APPEND bisheng_args "-Dg_tilingKey=g_tilingKey_${cpp_stem}")
    list(APPEND bisheng_args -x cce)
    list(APPEND bisheng_args ${cpp_with_path})
    if(ARGC GREATER 3)
        # CANN exposes SDK headers through symlinks containing relative includes.
        # Treat them as system headers; -MMD tracks the operator and project headers.
        set(sdk_include -isystem)
        list(APPEND bisheng_args -dc -ffunction-sections -fdata-sections)
    else()
        set(sdk_include -I)
        list(APPEND bisheng_args -emit-llvm -c -mllvm -disable-llvm-optzns)
    endif()
    list(APPEND bisheng_args --cce-auto-sync=off)
    list(APPEND bisheng_args --cce-aicore-only)
    list(APPEND bisheng_args --cce-generic-addrspace=off)
    # Neutralize __global__ (= __attribute__((cce_kernel)), the kernel-ENTRY
    # marker) for every TU
    list(APPEND bisheng_args -include ${_TEMPLATE_SOURCE_DIR}/ascendc_entry_neutralize.h)

    if ((${core_type} STREQUAL "mix_aic") OR (${core_type} STREQUAL "mix_aiv"))
        list(APPEND bisheng_args -cce-enable-mix)
        list(APPEND bisheng_args -mllvm -enable-mix=true)
    endif ()

    if ((${core_type} STREQUAL "aic") OR (${core_type} STREQUAL "mix_aic"))
        if (${platform_type} STREQUAL "Ascend910D")
            list(APPEND bisheng_args --cce-aicore-arch=dav-c310-cube)
            set(bc_arch_suffix ".c310")
        else ()
            list(APPEND bisheng_args --cce-aicore-arch=dav-c220-cube)
            set(bc_arch_suffix ".c220")
        endif ()
        list(APPEND bisheng_args --cce-enable-print)
        if (${core_type} STREQUAL "aic")
            string(REGEX REPLACE ".cpp" ".aic${bc_arch_suffix}.bc" bc_name ${cpp_name})
        else ()
            string(REGEX REPLACE ".cpp" ".mix.aic${bc_arch_suffix}.bc" bc_name ${cpp_name})
        endif ()
    elseif ((${core_type} STREQUAL "aiv") OR (${core_type} STREQUAL "mix_aiv"))
        if (${platform_type} STREQUAL "Ascend910D")
            list(APPEND bisheng_args --cce-aicore-arch=dav-c310-vec)
            set(bc_arch_suffix ".c310")
        else ()
            list(APPEND bisheng_args --cce-aicore-arch=dav-c220-vec)
            set(bc_arch_suffix ".c220")
        endif ()
        list(APPEND bisheng_args --cce-enable-print)
        if (${core_type} STREQUAL "aiv")
            string(REGEX REPLACE ".cpp" ".aiv${bc_arch_suffix}.bc" bc_name ${cpp_name})
        else ()
            string(REGEX REPLACE ".cpp" ".mix.aiv${bc_arch_suffix}.bc" bc_name ${cpp_name})
        endif ()
    elseif (${core_type} STREQUAL "host")
        string(REGEX REPLACE ".cpp" ".host.bc" bc_name ${cpp_name})
    else ()
        message(FATAL_ERROR "Core type must be aic/mix_aic/aiv/mix_aiv or host.")
    endif ()

    if (${core_type} STREQUAL "host")
        message(STATUS "Running on host platform.")
    else ()
        if (NOT ${platform_type} STREQUAL "Ascend910B" AND
            NOT ${platform_type} STREQUAL "Ascend910D")
            message(FATAL_ERROR
                    "Unsupported platform! Currently support Ascend910B and Ascend910D.")
        endif ()
    endif ()

    list(APPEND bisheng_args -std=c++17)
    if ("${platform_type}" STREQUAL "Ascend910D")
        list(APPEND bisheng_args -I ${CMAKE_CURRENT_SOURCE_DIR}/include)
    endif ()
    list(APPEND bisheng_args -I ${INCLUDE_PATH})
    # Shmem device headers: ops under 3rdparty/ascendc-ops may include shmem.h
    # (e.g. communication-fused kernels). Same paths as bishengir's
    # compile_shmem_to_bc -- include/ for the public API, src/device/ for the
    # internal shmemi_* headers, and src/ for shared host_device/ headers.
    list(APPEND bisheng_args -I ${PROJECT_SOURCE_DIR}/3rdparty/shmem/include/)
    list(APPEND bisheng_args -I ${PROJECT_SOURCE_DIR}/3rdparty/shmem/src/)
    list(APPEND bisheng_args -I ${PROJECT_SOURCE_DIR}/3rdparty/shmem/src/device/)

    # Megakernel blade headers: ops under 3rdparty/ascendc-ops include
    # mk_sync.h (blade/runtime/include) and logger.h
    # (blade/builder/include) exactly as the vendor examples build does
    # (-I$MK_SOURCE_DIR/blade/...). They are vendored under
    # models_blade/include (resynced on megakernel upgrades) so the
    # compile does not depend on the vendored tree's internal layout.
    list(APPEND bisheng_args
        -I ${PROJECT_SOURCE_DIR}/python/triton_dist/mega_kernel_ascend/models_blade/include)

    # catlass headers for ascendC op_kernel sources. 910D is the A5
    # platform: -DENABLE_PLATFORM_A5 is used in ascendC megakernel.
    if (${platform_type} STREQUAL "Ascend910D")
        list(APPEND bisheng_args -I ${PROJECT_SOURCE_DIR}/3rdparty/catlass_a5/include/)
        list(APPEND bisheng_args -DCATLASS_ARCH=3510)
        list(APPEND bisheng_args -DENABLE_PLATFORM_A5)
    else ()
        list(APPEND bisheng_args -I ${PROJECT_SOURCE_DIR}/3rdparty/catlass/include/)
        list(APPEND bisheng_args -DCATLASS_ARCH=2201)
        list(APPEND bisheng_args -DENABLE_PLATFORM_A3)
    endif ()

    if (EXTRA_INCLUDE_PATH)
        list(APPEND bisheng_args -I ${EXTRA_INCLUDE_PATH})
    endif()
    list(APPEND bisheng_args ${sdk_include} $ENV{ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/)
    list(APPEND bisheng_args ${sdk_include} $ENV{ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/impl)
    list(APPEND bisheng_args ${sdk_include} $ENV{ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/interface)
    if (CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
        list(APPEND bisheng_args ${sdk_include} $ENV{ASCEND_HOME_PATH}/aarch64-linux/include/)
    elseif (CMAKE_SYSTEM_PROCESSOR MATCHES "x86")
        list(APPEND bisheng_args ${sdk_include} $ENV{ASCEND_HOME_PATH}/x86_64-linux/include/)
    endif ()

    if(CMAKE_SYSROOT)
        list(APPEND bisheng_args --sysroot=${CMAKE_SYSROOT})
    endif()

    if(ARGC GREATER 3)
        set(object "${ARGV3}")
        add_custom_command(OUTPUT "${object}"
            COMMAND "${BISHENG_TOOL}" ${bisheng_args} -MMD -MF "${object}.d" -o "${object}"
            DEPENDS "${cpp_with_path}" "${BISHENG_TOOL}"
            DEPFILE "${object}.d" VERBATIM)
    else()
        execute_process(COMMAND "${BISHENG_TOOL}" ${bisheng_args} -o "${bc_name}"
            WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}" RESULT_VARIABLE result)
        if(NOT result EQUAL 0)
            message(FATAL_ERROR "Failed to compile ${cpp_name} for ${core_type}: ${result}")
        endif()
    endif()
endfunction()

# Higher-level wrapper: auto-glob *.cpp in this dir and compile each (ported
# verbatim from bishengir). Usage: compile_cpp_to_bc(<core_type> <platform_type>
# [cpp_file ...]); when no cpp files are listed, globs *.cpp in this dir.
function(compile_cpp_to_bc)
    set (core_type " ")
    set (platform_type " ")

    set(core_type ${ARGV0})
    if(NOT ${ARGV0} STREQUAL "host")
        set(platform_type ${ARGV1})
    endif ()

    if (ARGC GREATER 2)
        list(SUBLIST ARGV 2 -1 cpp_list)
        set(explicit_cpp_list)
        foreach (cpp_source ${cpp_list})
            if (IS_ABSOLUTE "${cpp_source}")
                list(APPEND explicit_cpp_list "${cpp_source}")
            else ()
                list(APPEND explicit_cpp_list
                     "${CMAKE_CURRENT_SOURCE_DIR}/${cpp_source}")
            endif ()
        endforeach ()
        set(cpp_list ${explicit_cpp_list})
    else ()
        file(GLOB cpp_list "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
    endif ()
    foreach (cpp_with_path ${cpp_list})
        if (ENABLE_CPU_TRACE_INTRINSIC AND
            (NOT ${core_type} STREQUAL "mix_aic") AND
            (NOT ${core_type} STREQUAL "mix_aiv"))
            message(FATAL_ERROR "compile_single_cpp_to_bc_debug not available in triton_dist copy.")
        else ()
            compile_device_source(${cpp_with_path} ${core_type} ${platform_type})
        endif ()
    endforeach ()
endfunction()

# Ported verbatim from bishengir/lib/Template/CMakeLists.txt
# (link_one_arch_to_meta_op + link_all_to_meta_op): merge every *.cpp's
# per-variant bitcode under the calling directory into one megakernel_op.*.bc
# per variant, then remove the raw inputs. Empty groups are skipped, so the
# number of outputs equals the number of variants actually compiled.
function(link_one_arch_to_meta_op arch output_suffix)
    set(BITCODE_OUTPUT_DIR "${CMAKE_BINARY_DIR}/lib")

    if("${arch}" STREQUAL "")
        set(aic_glob "*.aic.bc")
        set(aiv_glob "*.aiv.bc")
        set(mix_aic_glob "*.mix.aic.bc")
        set(mix_aiv_glob "*.mix.aiv.bc")
    else()
        set(aic_glob "*.aic.${arch}.bc")
        set(aiv_glob "*.aiv.${arch}.bc")
        set(mix_aic_glob "*.mix.aic.${arch}.bc")
        set(mix_aiv_glob "*.mix.aiv.${arch}.bc")
    endif()

    file(GLOB_RECURSE aic_op_list     "${CMAKE_CURRENT_BINARY_DIR}/${aic_glob}")
    file(GLOB_RECURSE aiv_op_list     "${CMAKE_CURRENT_BINARY_DIR}/${aiv_glob}")
    file(GLOB_RECURSE mix_aic_op_list "${CMAKE_CURRENT_BINARY_DIR}/${mix_aic_glob}")
    file(GLOB_RECURSE mix_aiv_op_list "${CMAKE_CURRENT_BINARY_DIR}/${mix_aiv_glob}")
    list(REMOVE_ITEM aic_op_list ${mix_aic_op_list})
    list(REMOVE_ITEM aiv_op_list ${mix_aiv_op_list})

    # Output stem differs from upstream's meta_op: bishengir's own install
    # already ships tools/bishengir/lib/meta_op.*.bc, so keep this repo's
    # merged megakernel bitcode under a distinct name.
    set(output_aic_file_name     "${BITCODE_OUTPUT_DIR}/megakernel_op.aic${output_suffix}.bc")
    set(output_aiv_file_name     "${BITCODE_OUTPUT_DIR}/megakernel_op.aiv${output_suffix}.bc")
    set(output_mix_aic_file_name "${BITCODE_OUTPUT_DIR}/megakernel_op.mix.aic${output_suffix}.bc")
    set(output_mix_aiv_file_name "${BITCODE_OUTPUT_DIR}/megakernel_op.mix.aiv${output_suffix}.bc")

    foreach(pair "aic_op_list;${output_aic_file_name};${aic_glob}"
                 "aiv_op_list;${output_aiv_file_name};${aiv_glob}"
                 "mix_aic_op_list;${output_mix_aic_file_name};${mix_aic_glob}"
                 "mix_aiv_op_list;${output_mix_aiv_file_name};${mix_aiv_glob}")
        list(GET pair 0 list_var)
        list(GET pair 1 out_file)
        list(GET pair 2 glob_pat)
        set(current_files ${${list_var}})
        if(NOT current_files)
            message(STATUS "No ${glob_pat} files found, skip linking ${out_file}")
            continue()
        endif()
        set(link_args ${current_files} "-o" ${out_file})
        string(REGEX REPLACE ";" " " link_command "${LLVM_LINK_TOOL} ${link_args}")
        message("-- command of link multi ${glob_pat} to ${out_file} is ${link_command}")
        execute_process(
                COMMAND ${LLVM_LINK_TOOL} ${link_args}
                RESULT_VARIABLE llvm_link_result
        )
        if(NOT llvm_link_result EQUAL 0)
            message(FATAL_ERROR "llvm-link failed for ${out_file} with exit code ${llvm_link_result}")
        endif()
        if (NOT EXISTS "${out_file}")
            message(FATAL_ERROR "llvm-link failed, \
please check ${out_file} exist or not!")
        endif ()
        execute_process(
                COMMAND rm ${current_files}
        )
    endforeach()
endfunction()

function(link_all_to_meta_op)
    set(BITCODE_OUTPUT_DIR "${CMAKE_BINARY_DIR}/lib")
    file(MAKE_DIRECTORY ${BITCODE_OUTPUT_DIR})

    # c220 (Ascend910B / A3): use .c220 suffix.
    link_one_arch_to_meta_op("c220" ".c220")

    # c310 (Ascend910D / A5): use .c310 suffix.
    link_one_arch_to_meta_op("c310" ".c310")

    # Link host bitcode (arch-agnostic). Unlike upstream (which always has a
    # Host/ component), this repo's Megakernel dir has no host cpp, so skip
    # when empty.
    file(GLOB_RECURSE all_host_op_list "${CMAKE_CURRENT_BINARY_DIR}/*.host.bc")
    if(NOT all_host_op_list)
        message(STATUS "No *.host.bc files found, skip linking host.bc")
        return()
    endif()
    set(output_host_file_name "${BITCODE_OUTPUT_DIR}/host.bc")
    set(host_link_args ${all_host_op_list} "-o" ${output_host_file_name})
    string(REGEX REPLACE ";" " " host_link_command "${LLVM_LINK_TOOL} ${host_link_args}")
    message("-- command of link multi .host.bc to host.bc is ${host_link_command}")
    execute_process(
            COMMAND ${LLVM_LINK_TOOL} ${host_link_args}
            RESULT_VARIABLE host_link_result
    )
    if(NOT host_link_result EQUAL 0)
        message(FATAL_ERROR "llvm-link failed for ${output_host_file_name} with exit code ${host_link_result}")
    endif()

    if (NOT EXISTS "${output_host_file_name}")
        message(FATAL_ERROR "llvm-link failed, \
please check ${output_host_file_name} exist or not!")
    endif ()

    execute_process(
            COMMAND rm ${all_host_op_list}
    )

endfunction()

add_subdirectory(Megakernel)
