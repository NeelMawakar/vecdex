cmake_minimum_required(VERSION 3.20)
project(vecdex VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# VECDEX_SANITIZE: "", "address", "thread". "address" also enables UBSan.
set(VECDEX_SANITIZE "" CACHE STRING "Sanitizer: address (with undefined) or thread")
option(VECDEX_BUILD_TESTS "Build the tests" ON)

add_library(vecdex_warnings INTERFACE)
target_compile_options(vecdex_warnings INTERFACE -Wall -Wextra -Wpedantic -Wconversion -Werror)

if(VECDEX_SANITIZE STREQUAL "address")
  set(_san -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer)
elseif(VECDEX_SANITIZE STREQUAL "thread")
  set(_san -fsanitize=thread -fno-omit-frame-pointer)
elseif(NOT VECDEX_SANITIZE STREQUAL "")
  message(FATAL_ERROR "VECDEX_SANITIZE must be empty, address or thread")
endif()

add_library(vecdex src/version.cpp src/metric.cpp src/flat_index.cpp src/hnsw_index.cpp
  src/kernels.cpp src/kernels_scalar.cpp src/persist.cpp src/pq.cpp)
set_target_properties(vecdex PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(vecdex PUBLIC include)
target_include_directories(vecdex PRIVATE src)

# The AVX2 file alone gets -mavx2 -mfma; the rest of the library runs on any x86-64.
# Whether the CPU can run it is decided at runtime in kernels.cpp.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_sources(vecdex PRIVATE src/kernels_avx2.cpp)
  set_source_files_properties(src/kernels_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
  target_compile_definitions(vecdex PRIVATE VECDEX_HAVE_AVX2)
endif()
target_compile_definitions(vecdex PRIVATE VECDEX_VERSION="${PROJECT_VERSION}")
target_link_libraries(vecdex PRIVATE vecdex_warnings)
if(_san)
  target_compile_options(vecdex PUBLIC ${_san})
  target_link_options(vecdex PUBLIC ${_san})
endif()

if(VECDEX_BUILD_TESTS)
  include(FetchContent)
  FetchContent_Declare(Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG v3.5.2)
  FetchContent_MakeAvailable(Catch2)
  enable_testing()
  add_executable(vecdex_tests tests/test_version.cpp tests/test_flat_index.cpp tests/test_hnsw_index.cpp tests/test_kernels.cpp tests/test_persistence.cpp tests/test_concurrency.cpp tests/test_deletes.cpp tests/test_pq.cpp)
  target_link_libraries(vecdex_tests PRIVATE vecdex vecdex_warnings Catch2::Catch2WithMain)
  add_test(NAME vecdex_tests COMMAND vecdex_tests)
endif()

# Measurement programs (not built by default): cmake -DVECDEX_BUILD_TOOLS=ON
option(VECDEX_BUILD_TOOLS "Build the measurement programs in tools/" OFF)
if(VECDEX_BUILD_TOOLS)
  add_executable(measure_deletes tools/measure_deletes.cpp)
  target_link_libraries(measure_deletes PRIVATE vecdex vecdex_warnings)
  add_executable(measure_pq tools/measure_pq.cpp)
  target_link_libraries(measure_pq PRIVATE vecdex vecdex_warnings)
endif()

# Python extension: cmake -DVECDEX_BUILD_PYTHON=ON (needs `pip install nanobind numpy`).
option(VECDEX_BUILD_PYTHON "Build the Python module" OFF)
if(VECDEX_BUILD_PYTHON)
  find_package(Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED)
  execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_VARIABLE nanobind_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
  find_package(nanobind CONFIG REQUIRED)
  nanobind_add_module(vecdex_py python/bindings.cpp)
  set_target_properties(vecdex_py PROPERTIES OUTPUT_NAME vecdex
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python")
  target_link_libraries(vecdex_py PRIVATE vecdex)
  if(VECDEX_BUILD_TESTS)
    add_test(NAME python_tests
      COMMAND "${Python_EXECUTABLE}" -m pytest -q "${CMAKE_SOURCE_DIR}/tests/python")
    set_tests_properties(python_tests PROPERTIES ENVIRONMENT "PYTHONPATH=${CMAKE_BINARY_DIR}/python")
  endif()
endif()
