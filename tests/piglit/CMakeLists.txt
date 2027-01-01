# The hash in fetch.cmake pins the archive (including its directory name).
set(rev ef051996bc4d272a5d276fedd5b0689d20012af9)
set(root "${CMAKE_CURRENT_BINARY_DIR}/piglit/piglit-main-${rev}-tests-spec-arb_bindless_texture/tests/spec/arb_bindless_texture")
set(sources "${root}/common.c")
foreach(name border-color conversions errors handles illegal legal limit uint64_attribs uniform)
  list(APPEND sources "${root}/${name}.c")
  set_source_files_properties("${root}/${name}.c" PROPERTIES COMPILE_DEFINITIONS "PIGLIT_CASE=\"api/${name}\"")
endforeach()
add_custom_command(OUTPUT ${sources} "${root}/common.h"
  COMMAND ${CMAKE_COMMAND} -Drev=${rev} -P ${CMAKE_CURRENT_SOURCE_DIR}/fetch.cmake
  DEPENDS fetch.cmake COMMENT "Preparing pinned Piglit bindless tests" VERBATIM)
add_executable(mglpiglit EXCLUDE_FROM_ALL runner.cpp execution.cpp api.cpp ../host/harness.cpp ${sources})
target_include_directories(mglpiglit PRIVATE . ../host ${CMAKE_SOURCE_DIR}/include ${CMAKE_BINARY_DIR}/gen)
target_link_libraries(mglpiglit PRIVATE metalgldrv)
target_compile_definitions(mglpiglit PRIVATE PIGLIT_ROOT="${root}")
set_target_properties(mglpiglit PROPERTIES BUILD_RPATH "${CMAKE_BINARY_DIR}")
add_custom_target(check-bindless
  COMMAND ${CMAKE_COMMAND} -E env METALGLDRV_EXPERIMENTAL_BINDLESS=1 MGLTEST_CORE=1
          $<TARGET_FILE:mgltest> bindless
  # Multisample images require strict mode even on a native MSAA device.
  COMMAND ${CMAKE_COMMAND} -E env METALGLDRV_EXPERIMENTAL_BINDLESS=1 MGLTEST_CORE=1 METALGLDRV_STRICT=1
          $<TARGET_FILE:mgltest> bindless_ms_layers bindless_sparse_ms_layers
  COMMAND mglpiglit
  DEPENDS mgltest mglpiglit USES_TERMINAL VERBATIM)
