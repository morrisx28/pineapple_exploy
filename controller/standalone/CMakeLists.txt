# Standalone build of cmd_torque_latency: needs only unitree_sdk2, not exploy,
# onnxruntime or yaml-cpp.
#   cmake -S controller/standalone -B controller/standalone/build && cmake --build controller/standalone/build
# The main controller project (controller/CMakeLists.txt) builds it too.
cmake_minimum_required(VERSION 3.16)
project(cmd_torque_latency LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

list(APPEND CMAKE_PREFIX_PATH /opt/unitree_robotics)
find_package(unitree_sdk2 REQUIRED)
find_package(Threads REQUIRED)

add_executable(cmd_torque_latency cmd_torque_latency.cpp)
target_link_libraries(cmd_torque_latency PRIVATE unitree_sdk2 Threads::Threads)
target_compile_options(cmd_torque_latency PRIVATE -Wall -Wextra)
