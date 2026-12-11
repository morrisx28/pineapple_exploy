# nlohmann_json as an imported header-only target.
#
# The top-level CMakeLists downloads the release headers and sets
# nlohmann_json_INCLUDE_DIR. An imported target (rather than the project's own
# CMake target) keeps exploy's install(EXPORT) valid.

if(NOT nlohmann_json_INCLUDE_DIR)
  find_path(nlohmann_json_INCLUDE_DIR nlohmann/json.hpp)
endif()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(nlohmann_json REQUIRED_VARS nlohmann_json_INCLUDE_DIR)

if(nlohmann_json_FOUND AND NOT TARGET nlohmann_json::nlohmann_json)
  add_library(nlohmann_json::nlohmann_json INTERFACE IMPORTED)
  set_target_properties(nlohmann_json::nlohmann_json PROPERTIES
    INTERFACE_INCLUDE_DIRECTORIES "${nlohmann_json_INCLUDE_DIR}")
endif()
