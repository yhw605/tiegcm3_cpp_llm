cmake_minimum_required(VERSION 3.30)

# C is only needed for NetCDF with MPI-IO: its CMake package looks for the MPI C component.
project(tiegcm_cpp LANGUAGES CXX C)

option(TIEGCM_ENABLE_FORTRAN_REF
  "Enable Fortran reference differential tests (requires a Fortran compiler)"
  OFF)
if(TIEGCM_ENABLE_FORTRAN_REF)
  # The conda activation script sets $FC to the Fortran compiler; pick it up before enabling Fortran.
  if(DEFINED ENV{FC} AND NOT CMAKE_Fortran_COMPILER)
    set(CMAKE_Fortran_COMPILER "$ENV{FC}")
  endif()
  enable_language(Fortran)
endif()

# Original Fortran model under ../tiegcm/src does not participate in this build
# and is not modified. apex uses C++'s own copy at cpp/fortran/apex.F90 (only
# differs by a magnetic coefficient injection hook; see its file header).

# Default IGRF generation: official IAGA V-MOD coefficient file pinned verbatim
# in the repo (currently IGRF-14, from https://wdc.kugi.kyoto-u.ac.jp/igrf/coef/igrf14coeffs.txt).
# electrodynamics uses it as the default coefficient source for ApexFortranBackend;
# tests and magnetic.igrf_coeffs can override it.
set(TIEGCM_IGRF_COEFFS_FILE "${CMAKE_SOURCE_DIR}/data/igrf/igrf14coeffs.txt")

# Configure inside the activated cpp23 conda environment:
#   cmake -S cpp -B cpp/build -G Ninja
#   cmake --build cpp/build
# For timing and performance comparisons, use a separate build directory instead
# of reusing the daily dev build:
#   cmake -G Ninja -S cpp -B cpp/build-o2 -DCMAKE_BUILD_TYPE=RelWithDebInfo
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Do not leave build type empty: empty defaults to GCC's -O0, and -O0 vs -O2
# differ by 10.6x in absolute timing on the same code (doc 20, sec 6.10).
# Statements like "took X seconds" or "faster/slower than Fortran" are only
# meaningful with an explicit optimization level, and the 1e-12 absolute baselines
# in `test_temperature` also need a documented build level. Default to Debug
# (`-g -O0`), matching the historical unconfigured level while making it explicit
# without altering any numerical values.
# Measured (2026-10-15): all 196 items pass under RelWithDebInfo with bit-exact
# absolute baselines, and total runtime drops from 90.6 s to 34.2 s -- so
# baselines are independent of optimization level, while timings must state it.
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Debug CACHE STRING
    "空值等于 -O0。日常开发用 Debug；计时与效率结论请用 RelWithDebInfo 的独立目录"
    FORCE)
  message(STATUS
    "CMAKE_BUILD_TYPE 未指定 -> Debug（-g -O0）。要量性能请另配一套目录："
    "cmake -G Ninja -S cpp -B cpp/build-o2 -DCMAKE_BUILD_TYPE=RelWithDebInfo")
endif()

# Performance builds (RelWithDebInfo) enable AVX2 vectorization uniformly:
# -mavx2 doubles auto-vectorization width from 16 to 32 bytes (confirmed by
# -fopt-info showing 32-byte vectors in many loops); -mno-fma keeps contraction
# semantics consistent with baseline (no FMA contraction choices introduced);
# -fno-math-errno allows sqrt/log/exp calls to be vectorized (otherwise libm
# calls block loop vectorization, verified on magpres). None of these three
# alter arithmetic, only execution width/calling convention; 1-step gate threshold
# is 6e-8 relative, and 73+11+14 all pass with consistent back-to-back A/B
# direction (doc 20, sec 6.185). Target host is Cascade Lake (AVX2+FMA+AVX512);
# remove these three flags below if running on a host without AVX2.
if(CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo")
  add_compile_options(-mavx2 -mno-fma -fno-math-errno)
  # LTO: cross-TU inlining. Measured on the same window: 24-step loop 11.6-12.0 s
  # vs 12.0-12.6 s (-3~5%), 77+12 gates all green (doc 20, sec 6.198). PGO hurts
  # performance on this codebase (sec 6.197); do not enable it alongside LTO.
  # Profiling builds with -pg (build-prof) must pass -DTIEGCM_LTO=OFF, or gprof loses call graphs.
  option(TIEGCM_LTO "RelWithDebInfo 构建设 -flto（生产用；profiling 构建请关）" ON)
  if(TIEGCM_LTO)
    add_compile_options(-flto=auto)
    add_link_options(-flto=auto)
  endif()
endif()

if(DEFINED ENV{CONDA_PREFIX})
  list(PREPEND CMAKE_PREFIX_PATH
    "$ENV{CONDA_PREFIX}"
    "$ENV{CONDA_PREFIX}/share/eigen3/cmake")
  list(APPEND CMAKE_BUILD_RPATH "$ENV{CONDA_PREFIX}/lib")
else()
  message(WARNING "CONDA_PREFIX is unset. Activate the cpp23 environment before configuring.")
endif()

find_package(MPI REQUIRED)
# FFTW3 double-precision real transforms (spectral analysis/synthesis in laplacian).
# Local MKL 2026.1 DFTI corrupts the heap after compute (see doc 21); DFTI is
# unusable in this environment, so FFTW is used instead.
find_library(TIEGCM_FFTW fftw3 REQUIRED)
# conda-forge currently provides Eigen 5. Its version file checks major-version
# compatibility, so do not write find_package(Eigen3 3.4).
find_package(Eigen3 REQUIRED CONFIG)
find_package(netCDF REQUIRED CONFIG)

find_package(jsoncpp REQUIRED CONFIG)
# Google Test: used by all unit tests (including comparison tests migrated from check_*).
# conda-forge gtest ships GTestConfig.cmake, so use CONFIG mode.
find_package(GTest REQUIRED CONFIG)
if(TARGET JsonCpp::JsonCpp)
  set(TIEGCM_JSONCPP JsonCpp::JsonCpp)
elseif(TARGET jsoncpp_lib)
  set(TIEGCM_JSONCPP jsoncpp_lib)
else()
  message(FATAL_ERROR "jsoncpp was found, but neither JsonCpp::JsonCpp nor jsoncpp_lib exists.")
endif()

# Intel MKL CMake package requires specifying the interface before find_package. GCC uses LP64 and sequential.
set(MKL_ARCH intel64)
set(MKL_LINK dynamic)
set(MKL_INTERFACE lp64)
set(MKL_THREADING sequential)
set(MKL_MPI openmpi)
set(ENABLE_BLACS OFF)
set(ENABLE_CDFT OFF)
set(ENABLE_SCALAPACK OFF)
find_package(MKL REQUIRED CONFIG)

if(TARGET netCDF::netcdf)
  set(TIEGCM_NETCDF netCDF::netcdf)
else()
  message(FATAL_ERROR "netCDF was found, but target netCDF::netcdf does not exist.")
endif()

enable_testing()

if(TIEGCM_ENABLE_FORTRAN_REF)
  add_subdirectory(fortran)
endif()
add_subdirectory(src)
add_subdirectory(tests)
