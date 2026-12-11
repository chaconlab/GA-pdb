# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.24)
project(gapdb
        VERSION 0.1.0
        DESCRIPTION "Geometric algebra tools for protein structures"
        LANGUAGES CXX)

option(GAPDB_BUILD_TESTS  "Build the C++ tests"      ON)
option(GAPDB_BUILD_BENCH  "Build the benchmarks"     ON)
option(GAPDB_BUILD_PYTHON "Build the Python module"  OFF)
option(GAPDB_ENABLE_CUDA  "Build the CUDA backend"   OFF)
option(GAPDB_USE_GEMMI    "Build structure I/O (needs gemmi)" ON)
option(GAPDB_NATIVE       "Tune host code for this CPU (-march=native)" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# ---------------------------------------------------------------------------
# Core: header-only. The kernels are templates so the compiler can specialise
# and vectorise them at the call site; the SIMD and CUDA backends below are
# separate translation units compiled with their own flags.
# ---------------------------------------------------------------------------
add_library(gapdb_core INTERFACE)
add_library(gapdb::core ALIAS gapdb_core)
target_include_directories(gapdb_core INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_features(gapdb_core INTERFACE cxx_std_17)

# Detect the SIMD level available for the host, used by the batch backends.
include(CheckCXXSourceCompiles)
check_cxx_source_compiles("
  #include <arm_neon.h>
  int main(){ float64x2_t v = vdupq_n_f64(1.0); return (int)vgetq_lane_f64(v,0); }"
  GAPDB_HAVE_NEON)
# The intrinsic needs -mavx2 to compile at all with GCC/clang on x86, so probe
# with it: the question is whether the toolchain can target AVX2 (reported
# only; GAPDB_NATIVE is what turns it on).
set(CMAKE_REQUIRED_FLAGS "-mavx2")
check_cxx_source_compiles("
  #include <immintrin.h>
  int main(){ __m256d v = _mm256_set1_pd(1.0); return (int)_mm256_cvtsd_f64(v); }"
  GAPDB_HAVE_AVX2)
unset(CMAKE_REQUIRED_FLAGS)
message(STATUS "gapdb: NEON=${GAPDB_HAVE_NEON} AVX2=${GAPDB_HAVE_AVX2}")

# -march=native lets the whole build use the host's ISA (AVX2+FMA on x86):
# 1-9% faster encode/decode on an i9-14900KF. It is opt-in because FMA
# contraction changes the last bits of every reconstruction (lossy RMSDs move
# in the 4th decimal at most), and the binaries then only run on CPUs with the
# same ISA. Exact-mode streams stayed exact across native and default builds
# in both directions (200 chains, 0 of 720,900 coordinates off grid): the
# ~1e-13 A drift is far below the deposition grid, but that is measured, not
# guaranteed.
if(GAPDB_NATIVE)
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag(-march=native GAPDB_HAVE_MARCH_NATIVE)
  if(GAPDB_HAVE_MARCH_NATIVE)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-march=native>)
    message(STATUS "gapdb: host code tuned with -march=native")
  else()
    message(WARNING "gapdb: GAPDB_NATIVE=ON but the compiler rejects -march=native")
  endif()
endif()

if(GAPDB_ENABLE_CUDA)
  # Without this CMake falls back to nvcc's oldest supported arch (sm_52 on
  # CUDA 12.x), which leaves a Blackwell or Ada card JIT-compiling PTX at
  # first launch. Build for the GPU in this machine unless told otherwise;
  # pass e.g. -DCMAKE_CUDA_ARCHITECTURES="89;120" for a portable binary.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  enable_language(CUDA)
  add_library(gapdb_cuda STATIC src/backbone_cuda.cu)
  target_link_libraries(gapdb_cuda PUBLIC gapdb::core)
  set_target_properties(gapdb_cuda PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
  # Whole-blob GPU decoder (src/decode_cuda.cu, include it from one .cu file).
  # It is bit-exact with gapdb::decode only without FMA contraction, on the
  # device and the host: anything that includes it must compile with these
  # flags, which linking gapdb::cuda_decode adds.
  add_library(gapdb_cuda_decode INTERFACE)
  add_library(gapdb::cuda_decode ALIAS gapdb_cuda_decode)
  target_link_libraries(gapdb_cuda_decode INTERFACE gapdb::core)
  target_compile_options(gapdb_cuda_decode INTERFACE
    $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false -Xcompiler=-ffp-contract=off>
    $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>)
  find_package(OpenMP QUIET)
  if(OpenMP_CXX_FOUND)
    target_compile_options(gapdb_cuda_decode INTERFACE
      $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)
    target_link_libraries(gapdb_cuda_decode INTERFACE OpenMP::OpenMP_CXX)
  endif()
  # The end-to-end device check. Only buildable where nvcc exists, and it
  # skips itself at runtime if no GPU is visible, so a toolkit-only machine
  # still configures.
  if(GAPDB_BUILD_TESTS)
    add_executable(test_cuda_device tests/test_cuda_device.cu)
    target_link_libraries(test_cuda_device PRIVATE gapdb::core)
    target_include_directories(test_cuda_device PRIVATE
                               ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    add_test(NAME test_cuda_device COMMAND test_cuda_device)
    set_tests_properties(test_cuda_device PROPERTIES
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    add_executable(test_cuda_decode tests/test_cuda_decode.cu)
    target_link_libraries(test_cuda_decode PRIVATE gapdb::cuda_decode)
    add_test(NAME test_cuda_decode COMMAND test_cuda_decode)
    set_tests_properties(test_cuda_decode PROPERTIES
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  endif()
  message(STATUS "gapdb: CUDA backend enabled")
endif()

# ---------------------------------------------------------------------------
# gemmi, for reading/writing PDB/mmCIF/.gz in C++. Prefer an installed copy;
# fetch if absent. Exposed via gapdb::io so gapdb::core stays header-only and
# dependency-free.
# ---------------------------------------------------------------------------
if(GAPDB_USE_GEMMI)
  find_package(gemmi QUIET)
  if(NOT gemmi_FOUND)
    include(FetchContent)
    FetchContent_Declare(gemmi
      GIT_REPOSITORY https://github.com/project-gemmi/gemmi.git
      GIT_TAG        v0.7.5
      GIT_SHALLOW    TRUE
      EXCLUDE_FROM_ALL)
    set(BUILD_GEMMI_PROGRAM OFF CACHE BOOL "" FORCE)
    set(USE_PYTHON OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(gemmi)
    # gemmi's own CMakeLists registers `cpptest` with EXCLUDE_FROM_ALL, which
    # causes ctest to fail with "Unable to find executable" unless disabled.
    if(TARGET cpptest)
      if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.28)
        set_property(TEST cpptest DIRECTORY "${gemmi_BINARY_DIR}" PROPERTY DISABLED TRUE)
      else()
        set_target_properties(cpptest PROPERTIES EXCLUDE_FROM_ALL FALSE)
      endif()
    endif()
  endif()
  add_library(gapdb_io INTERFACE)
  add_library(gapdb::io ALIAS gapdb_io)
  target_link_libraries(gapdb_io INTERFACE gapdb::core gemmi::gemmi_cpp)
  target_compile_definitions(gapdb_io INTERFACE GAPDB_HAVE_GEMMI=1)
  if(TARGET test_cuda_device)
    target_link_libraries(test_cuda_device PRIVATE gapdb::io)
  endif()
  if(TARGET test_cuda_decode)
    target_link_libraries(test_cuda_decode PRIVATE gapdb::io)
  endif()
  message(STATUS "gapdb: gemmi C++ I/O enabled (gapdb::io)")
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(GAPDB_BUILD_TESTS)
  enable_testing()
  # test_cuda_kernel compiles src/backbone_cuda.cu as host code through
  # tests/cuda_host_shim.hpp, so the kernel's arithmetic and indexing are
  # checked on every build even without NVIDIA hardware.
  foreach(t test_roundtrip test_costmap test_batch test_codec test_ca_codec test_sidechain
            test_state_anchor test_block_simd test_cuda_kernel test_bfactor
            test_optimize)
    add_executable(${t} tests/${t}.cpp)
    target_link_libraries(${t} PRIVATE gapdb::core)
    target_include_directories(${t} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    find_package(Threads REQUIRED)
    target_link_libraries(${t} PRIVATE Threads::Threads)
    add_test(NAME ${t} COMMAND ${t})
    # Tests that read fixtures run from the source tree.
    set_tests_properties(${t} PROPERTIES
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  endforeach()

  if(GAPDB_USE_GEMMI)
    target_link_libraries(test_costmap PRIVATE gapdb::io)
    target_link_libraries(test_optimize PRIVATE gapdb::io)
    add_executable(test_io tests/test_io.cpp)
    target_link_libraries(test_io PRIVATE gapdb::io Threads::Threads)
    add_test(NAME test_io COMMAND test_io)
    set_tests_properties(test_io PROPERTIES
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  endif()

  # Device-code generation for a real GPU architecture. nvcc does not exist
  # for macOS arm64, but clang's NVPTX backend plus include/gapdb/cuda_min.hpp
  # gets the kernel compiled to PTX anyway. The script skips, rather than
  # fails, where no clang carries that backend -- Apple's has it stripped.
  add_test(NAME cuda_ptx
           COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/compile_cuda_ptx.sh
                   ${CMAKE_CURRENT_SOURCE_DIR}/src/backbone_cuda.cu
                   ${CMAKE_CURRENT_SOURCE_DIR}/include)
endif()

if(GAPDB_BUILD_BENCH)
  add_executable(bench_block_simd bench/bench_block_simd.cpp)
  target_link_libraries(bench_block_simd PRIVATE gapdb::core)
  add_executable(bench_backbone bench/bench_backbone.cpp)
  target_link_libraries(bench_backbone PRIVATE gapdb::core)
  find_package(Threads REQUIRED)
  target_link_libraries(bench_backbone PRIVATE Threads::Threads)
  if(GAPDB_USE_GEMMI)
    add_executable(bench_datasets bench/bench_datasets.cpp)
    target_link_libraries(bench_datasets PRIVATE gapdb::io Threads::Threads)
    if(GAPDB_ENABLE_CUDA)
      # GPU vs CPU side-chain refinement (needs gemmi for the corpus).
      add_executable(bench_sc_cuda bench/bench_sc_cuda.cu)
      target_link_libraries(bench_sc_cuda PRIVATE gapdb::io Threads::Threads)
    endif()
  endif()
endif()

# ---------------------------------------------------------------------------
# Python module
# ---------------------------------------------------------------------------
if(GAPDB_BUILD_PYTHON)
  find_package(Python 3.8 REQUIRED COMPONENTS Interpreter Development.Module)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
  find_package(nanobind CONFIG REQUIRED)
  nanobind_add_module(_core NB_STATIC src/py_gapdb.cpp)
  target_link_libraries(_core PRIVATE gapdb::core)
  install(TARGETS _core LIBRARY DESTINATION gapdb)
endif()
