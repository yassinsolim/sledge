cmake_minimum_required(VERSION 3.22)

project(sledge
  VERSION 0.2.1
  DESCRIPTION "On-device Android native development and game optimization agent"
  HOMEPAGE_URL "https://github.com/yassinsolim/sledge"
  LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(SLEDGE_BUILD_TESTS "Build the unit tests" ON)
option(SLEDGE_WERROR "Treat compiler warnings as errors" OFF)
option(SLEDGE_SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer (host only)" OFF)

# Ship a self-contained binary by default when cross-compiling (adb / Shizuku
# deployments have no libc++_shared.so). Native Termux builds turn this off and
# link Termux's own libc++.
if(CMAKE_CROSSCOMPILING OR (CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT ANDROID))
  set(_sledge_static_stl_default ON)
else()
  set(_sledge_static_stl_default OFF)
endif()
option(SLEDGE_STATIC_STL "Link the C++ standard library statically" ${_sledge_static_stl_default})

find_package(Threads REQUIRED)

add_library(sledge_core STATIC
  src/core/json.cpp
  src/core/util.cpp
  src/core/term.cpp
  src/core/process.cpp
  src/core/device_shell.cpp
  src/core/http.cpp
  src/tools/device_probe.cpp
  src/tools/gpu_info.cpp
  src/tools/frame_stats.cpp
  src/tools/thermal_watch.cpp
  src/tools/perfetto_capture.cpp
  src/tools/logcat_inspect.cpp
  src/tools/workspace.cpp
  src/tools/packages.cpp
  src/tools/skills.cpp
  src/tools/extensions.cpp
  src/tools/todo.cpp
  src/tools/learn.cpp
  src/tools/registry.cpp
  src/agent/config.cpp
  src/agent/auth.cpp
  src/agent/tool_calls.cpp
  src/agent/llm_client.cpp
  src/agent/session.cpp
  src/agent/agent_loop.cpp
  src/agent/prompts.cpp
  src/server/web_ui.cpp
  src/server/web_assets.cpp
  src/server/rpc.cpp
)

target_include_directories(sledge_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_compile_definitions(sledge_core PUBLIC SLEDGE_VERSION="${PROJECT_VERSION}")
target_link_libraries(sledge_core PUBLIC Threads::Threads ${CMAKE_DL_LIBS})

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
  target_compile_options(sledge_core PUBLIC
    -Wall -Wextra -Wpedantic -Wshadow -Wnon-virtual-dtor -Wcast-align
    -Wunused -Wnull-dereference -Wdouble-promotion -Wformat=2
    -ffunction-sections -fdata-sections)
  if(SLEDGE_WERROR)
    target_compile_options(sledge_core PUBLIC -Werror)
  endif()
endif()

if(ANDROID)
  # Portable ARM64 baseline: Snapdragon 865 (Cortex-A77) and newer.
  # Do not raise this to armv8.6-a; i8mm is not available on older handhelds.
  target_compile_options(sledge_core PUBLIC -march=armv8.2-a+dotprod+fp16)
endif()

if(SLEDGE_SANITIZE AND NOT CMAKE_CROSSCOMPILING)
  target_compile_options(sledge_core PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(sledge_core PUBLIC -fsanitize=address,undefined)
endif()

function(sledge_configure_executable target)
  if(SLEDGE_STATIC_STL AND NOT APPLE)
    target_link_options(${target} PRIVATE -static-libstdc++)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      target_link_options(${target} PRIVATE -static-libgcc)
    endif()
  endif()
  if(APPLE)
    target_link_options(${target} PRIVATE -Wl,-dead_strip)
  elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_link_options(${target} PRIVATE -Wl,--gc-sections)
  endif()
endfunction()

add_executable(sledge src/main.cpp)
target_link_libraries(sledge PRIVATE sledge_core)
sledge_configure_executable(sledge)

if(ANDROID AND CMAKE_BUILD_TYPE STREQUAL "Release")
  target_link_options(sledge PRIVATE -s)
endif()

install(TARGETS sledge RUNTIME DESTINATION bin)

if(SLEDGE_BUILD_TESTS)
  enable_testing()
  foreach(test_name test_json test_parsers test_net test_omp_features)
    add_executable(${test_name} tests/${test_name}.cpp)
    target_link_libraries(${test_name} PRIVATE sledge_core)
    target_include_directories(${test_name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    sledge_configure_executable(${test_name})
    # The CLI tests (chat commands, pkg, rpc) run the built binary; they skip themselves when it is not there.
    if(test_name STREQUAL "test_omp_features")
      add_dependencies(${test_name} sledge)
      target_compile_definitions(${test_name} PRIVATE SLEDGE_CLI_PATH="$<TARGET_FILE:sledge>")
    endif()
    # Cross-compiled test binaries are pushed and run on the device instead.
    if(NOT CMAKE_CROSSCOMPILING)
      add_test(NAME ${test_name} COMMAND ${test_name})
      set_tests_properties(${test_name} PROPERTIES TIMEOUT 120)
    endif()
  endforeach()
endif()
