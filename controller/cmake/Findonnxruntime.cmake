# Find onnxruntime from an official release tarball (onnxruntime_ROOT) or a
# system install, and provide the imported target onnxruntime::onnxruntime.
#
# exploy includes <onnxruntime/core/session/onnxruntime_cxx_api.h>, the layout
# of conda and source installs. Release tarballs put the headers directly in
# include/, so for those a shim directory with that layout is generated.

find_path(onnxruntime_NESTED_INCLUDE_DIR onnxruntime/core/session/onnxruntime_cxx_api.h
  PATH_SUFFIXES include)
find_path(onnxruntime_FLAT_INCLUDE_DIR onnxruntime_cxx_api.h
  PATH_SUFFIXES include include/onnxruntime)
find_library(onnxruntime_LIBRARY NAMES onnxruntime PATH_SUFFIXES lib lib64)

if(onnxruntime_NESTED_INCLUDE_DIR)
  set(onnxruntime_INCLUDE_DIR "${onnxruntime_NESTED_INCLUDE_DIR}")
elseif(onnxruntime_FLAT_INCLUDE_DIR)
  set(_ort_shim "${CMAKE_BINARY_DIR}/onnxruntime_shim")
  file(GLOB _ort_headers "${onnxruntime_FLAT_INCLUDE_DIR}/*.h")
  foreach(_header IN LISTS _ort_headers)
    get_filename_component(_name "${_header}" NAME)
    configure_file("${_header}" "${_ort_shim}/onnxruntime/core/session/${_name}" COPYONLY)
  endforeach()
  set(onnxruntime_INCLUDE_DIR "${_ort_shim}" "${onnxruntime_FLAT_INCLUDE_DIR}")
endif()

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(onnxruntime
  REQUIRED_VARS onnxruntime_LIBRARY onnxruntime_INCLUDE_DIR)

if(onnxruntime_FOUND AND NOT TARGET onnxruntime::onnxruntime)
  add_library(onnxruntime::onnxruntime SHARED IMPORTED)
  set_target_properties(onnxruntime::onnxruntime PROPERTIES
    IMPORTED_LOCATION "${onnxruntime_LIBRARY}"
    INTERFACE_INCLUDE_DIRECTORIES "${onnxruntime_INCLUDE_DIR}")
endif()
