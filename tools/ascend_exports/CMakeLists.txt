cmake_minimum_required(VERSION 3.18)
project(TADeviceExports LANGUAGES NONE)

# Build TA ops with an installed TD/TA/NPUIR toolchain.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(TA_EXPORT_MANIFEST "" CACHE FILEPATH "Python file defining EXPORTS")
set(TA_EXPORT_DIR "${CMAKE_BINARY_DIR}/artifacts" CACHE PATH "Built device functions")
set(TA_EXPORT_ARCH "" CACHE STRING "Optional explicit Ascend target architecture")
if(NOT EXISTS "${TA_EXPORT_MANIFEST}")
  message(FATAL_ERROR "Set -DTA_EXPORT_MANIFEST=/absolute/path/to/exports.py")
endif()
get_filename_component(TA_EXPORT_MANIFEST "${TA_EXPORT_MANIFEST}" ABSOLUTE)
# Regenerate targets when EXPORTS changes.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${TA_EXPORT_MANIFEST}")
# --list returns op names separated by semicolons for CMake.
execute_process(
  COMMAND "${Python3_EXECUTABLE}" -m triton_dist.tools.ascend_exports
          --manifest "${TA_EXPORT_MANIFEST}" --list
  OUTPUT_VARIABLE export_names OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_VARIABLE export_errors RESULT_VARIABLE export_result)
if(NOT export_result EQUAL 0)
  message(FATAL_ERROR "Cannot read export manifest:\n${export_errors}")
endif()
set(arch_args)
if(TA_EXPORT_ARCH)
  list(APPEND arch_args --arch "${TA_EXPORT_ARCH}")
endif()
foreach(op IN LISTS export_names)
  # Recompile every selected op. ALL includes every op in the default build.
  add_custom_target(${op} ALL
    COMMAND "${Python3_EXECUTABLE}" -m triton_dist.tools.ascend_exports
            --manifest "${TA_EXPORT_MANIFEST}" --op "${op}"
            --output-dir "${TA_EXPORT_DIR}" ${arch_args}
    VERBATIM)
endforeach()
execute_process(
  COMMAND "${Python3_EXECUTABLE}" -m triton_dist.tools.ascend_exports
          --manifest "${TA_EXPORT_MANIFEST}" --list-groups
  OUTPUT_VARIABLE export_groups OUTPUT_STRIP_TRAILING_WHITESPACE
  ERROR_VARIABLE export_errors RESULT_VARIABLE export_result)
if(NOT export_result EQUAL 0)
  message(FATAL_ERROR "Cannot read export groups:\n${export_errors}")
endif()
foreach(group IN LISTS export_groups)
  add_custom_target(${group}
    COMMAND "${Python3_EXECUTABLE}" -m triton_dist.tools.ascend_exports
            --manifest "${TA_EXPORT_MANIFEST}" --op "${group}"
            --output-dir "${TA_EXPORT_DIR}" ${arch_args}
    VERBATIM)
endforeach()
message(STATUS "TA export artifacts: ${TA_EXPORT_DIR}")
