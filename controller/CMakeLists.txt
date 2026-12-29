cmake_minimum_required(VERSION 3.24)
project(pineapple_exploy_controller LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
list(APPEND CMAKE_PREFIX_PATH /opt/unitree_robotics)
get_filename_component(PINEAPPLE_EXPLOY_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

include(FetchContent)

# Header-only nlohmann_json; see cmake/Findnlohmann_json.cmake.
FetchContent_Declare(nlohmann_json_headers
  URL https://github.com/nlohmann/json/releases/download/v3.11.3/include.zip
  SOURCE_SUBDIR do-not-add
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
FetchContent_MakeAvailable(nlohmann_json_headers)
set(nlohmann_json_INCLUDE_DIR "${nlohmann_json_headers_SOURCE_DIR}/include")

# exploy's C++ runtime, without its own tests.
set(BUILD_TESTING OFF)
add_subdirectory(third_party/exploy/control exploy EXCLUDE_FROM_ALL)
# exploy builds with -Werror. GCC 13 at -O2/-O3 reports known false positives
# in libstdc++'s vector copies (e.g. -Wstringop-overflow in stl_algobase.h);
# keep them as warnings for exploy only, without touching its sources.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 12)
  target_compile_options(exploy PRIVATE
    -Wno-error=stringop-overflow
    -Wno-error=stringop-overread
    -Wno-error=array-bounds
    -Wno-error=restrict
    -Wno-error=maybe-uninitialized)
endif()

find_package(unitree_sdk2 REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(Threads REQUIRED)
if(TARGET yaml-cpp::yaml-cpp)
  set(YAML_CPP_TARGET yaml-cpp::yaml-cpp)
else()
  set(YAML_CPP_TARGET yaml-cpp)
endif()

# Everything but DDS and main, so tests can link it without a network.
add_library(pineapple_exploy_core STATIC
  src/config.cpp
  src/robot_state.cpp
  src/teleop.cpp
  src/modes.cpp
  src/safety.cpp
  src/policy.cpp
  src/csv_logger.cpp
)
target_include_directories(pineapple_exploy_core PUBLIC include)
target_link_libraries(pineapple_exploy_core PUBLIC
  exploy::exploy ${YAML_CPP_TARGET} Threads::Threads)
target_compile_options(pineapple_exploy_core PRIVATE -Wall -Wextra)

add_executable(pineapple_exploy_controller src/main.cpp src/dds_link.cpp)
target_link_libraries(pineapple_exploy_controller PRIVATE pineapple_exploy_core unitree_sdk2)
target_compile_definitions(pineapple_exploy_controller PRIVATE
  PINEAPPLE_EXPLOY_ROOT="${PINEAPPLE_EXPLOY_ROOT}")
target_compile_options(pineapple_exploy_controller PRIVATE -Wall -Wextra)

# End-to-end actuation latency over DDS (see src/latency_probe.cpp).
add_executable(pineapple_exploy_latency_probe src/latency_probe.cpp src/dds_link.cpp)
target_link_libraries(pineapple_exploy_latency_probe PRIVATE pineapple_exploy_core unitree_sdk2)
target_compile_definitions(pineapple_exploy_latency_probe PRIVATE
  PINEAPPLE_EXPLOY_ROOT="${PINEAPPLE_EXPLOY_ROOT}")
target_compile_options(pineapple_exploy_latency_probe PRIVATE -Wall -Wextra)

# The same measurement as one file on unitree_sdk2 alone; also builds on its
# own from standalone/CMakeLists.txt.
add_executable(cmd_torque_latency standalone/cmd_torque_latency.cpp)
target_link_libraries(cmd_torque_latency PRIVATE unitree_sdk2 Threads::Threads)
target_compile_options(cmd_torque_latency PRIVATE -Wall -Wextra)

option(PINEAPPLE_EXPLOY_TESTS "Build the replay tests" ON)
if(PINEAPPLE_EXPLOY_TESTS)
  enable_testing()
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.tar.gz
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(googletest)

  set(PINEAPPLE_TEST_MODEL "pineapple_v3_flat" CACHE STRING "models/<name> to replay")
  add_executable(replay_test test/replay_test.cpp)
  target_link_libraries(replay_test PRIVATE pineapple_exploy_core GTest::gtest_main)
  target_compile_definitions(replay_test PRIVATE
    PINEAPPLE_EXPLOY_ROOT="${PINEAPPLE_EXPLOY_ROOT}"
    PINEAPPLE_TEST_MODEL_DIR="${PINEAPPLE_EXPLOY_ROOT}/models/${PINEAPPLE_TEST_MODEL}")
  include(GoogleTest)
  gtest_discover_tests(replay_test)

  add_executable(csv_logger_test test/csv_logger_test.cpp)
  target_link_libraries(csv_logger_test PRIVATE pineapple_exploy_core GTest::gtest_main)
  gtest_discover_tests(csv_logger_test)

  # Golden replay of every exported model that has golden data.
  file(GLOB _goldens "${PINEAPPLE_EXPLOY_ROOT}/models/*/golden.json")
  foreach(_golden IN LISTS _goldens)
    get_filename_component(_model_dir "${_golden}" DIRECTORY)
    get_filename_component(_model "${_model_dir}" NAME)
    add_test(NAME replay_${_model}
      COMMAND replay_test --gtest_filter=Replay.MatchesPythonReference:Replay.StandPoseComesFromTheExport)
    set_tests_properties(replay_${_model} PROPERTIES
      ENVIRONMENT "PINEAPPLE_TEST_MODEL_DIR=${_model_dir}")
  endforeach()
endif()
