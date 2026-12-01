cmake_minimum_required(VERSION 3.30)

# C 只为带 MPI-IO 的 NetCDF：它的 CMake 包会再找 MPI 的 C 组件。
# Fortran 为 apex 过渡后端（cpp/fortran）。最终阶段 apex 改 C++ 后可去掉。
project(tiegcm_cpp LANGUAGES CXX C Fortran)

# conda 激活脚本把 Fortran 编译器放在 $FC。project() 前设好，供 enable 时使用。
if(DEFINED ENV{FC} AND NOT CMAKE_Fortran_COMPILER)
  set(CMAKE_Fortran_COMPILER "$ENV{FC}")
endif()

# ../tiegcm/src 下的原版 Fortran 模型不参与本构建、也不修改。apex 用的是
# cpp/fortran/apex.F90 那份 C++ 侧自己的拷贝（差异只有磁场系数注入口，见该文件头）。

# 默认 IGRF 世代：官方 IAGA V-MOD 系数文件原样 pin 在仓库里（本次为 IGRF-14，取自
# https://wdc.kugi.kyoto-u.ac.jp/igrf/coef/igrf14coeffs.txt）。electrodynamics 拿它
# 作 ApexFortranBackend 的默认系数来源，测试与 magnetic.igrf_coeffs 可以覆盖。
set(TIEGCM_IGRF_COEFFS_FILE "${CMAKE_SOURCE_DIR}/data/igrf/igrf14coeffs.txt")

# 在已激活的 conda 环境 cpp23 里配置：
#   cmake -S cpp -B cpp/build -G Ninja
#   cmake --build cpp/build
# 计时与效率比较要另开一套目录，别复用日常那套：
#   cmake -G Ninja -S cpp -B cpp/build-o2 -DCMAKE_BUILD_TYPE=RelWithDebInfo
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 构建类型不许留空。留空就是 GCC 默认的 -O0，而同一份代码 -O0 与 -O2 的绝对计时差
# 10.6 倍（20 号文档 §6.10）——「这一趟花了多少秒」「比 Fortran 快还是慢」这类话
# 只有写优化级别才有意义，而 `test_temperature` 那组 1e-12 的绝对基线同样要有个
# 记录时的档位可指。默认给 Debug：`-g -O0`，与历史上「没写类型」的实际级别相同，
# 只是把它写明，不改任何数值。
# 实测（2026-10-15）：RelWithDebInfo 下 196 项全绿，绝对基线一位不动，整套从 90.6
# 秒降到 34.2 秒——所以基线本身与优化级别无关，但计时结论必须带级别。
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Debug CACHE STRING
    "空值等于 -O0。日常开发用 Debug；计时与效率结论请用 RelWithDebInfo 的独立目录"
    FORCE)
  message(STATUS
    "CMAKE_BUILD_TYPE 未指定 -> Debug（-g -O0）。要量性能请另配一套目录："
    "cmake -G Ninja -S cpp -B cpp/build-o2 -DCMAKE_BUILD_TYPE=RelWithDebInfo")
endif()

# 性能构建（RelWithDebInfo）统一加 AVX2 向量化：-mavx2 让自动向量化从 16 字节
# 翻到 32 字节（-fopt-info 确认多处 32-byte vectors）；-mno-fma 保持融合语义与
# 基线一致（不引入 FMA 融合选择）；-fno-math-errno 让 sqrt/log/exp 这类调用可被
# 向量化（否则 libm 调用挡住循环向量化，magpres 已实测）。三项都不改算术，只改
# 执行宽度/调用约定；门限是 6e-8 相对（一步门），实测 73+11+14 全绿、背靠背 A/B
# 方向一致（20 号文档 §6.185）。目标机是 Cascade Lake（AVX2+FMA+AVX512），换机器
# 若无 AVX2，把这三项从下面这行删掉即可。
if(CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo")
  add_compile_options(-mavx2 -mno-fma -fno-math-errno)
  # LTO：跨编译单元内联。实测同窗口 24 步 loop 11.6–12.0 对 12.0–12.6（−3~5%），
  # 77+12 门全绿（20 号 §6.198）。PGO 在这份代码上是负收益（§6.197），不要一起开。
  # -pg 的 profiling 构建（build-prof）必须 -DTIEGCM_LTO=OFF，否则 gprof 拿不到调用图。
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
# FFTW3 双精度实数变换（laplacian 的谱分析/合成）。本机 MKL 2026.1 的 DFTI
# 在 compute 之后堆损坏（见 21 号文档），DFTI 在此环境不可用，改走 FFTW。
find_library(TIEGCM_FFTW fftw3 REQUIRED)
# conda-forge 当前是 Eigen 5。版本文件按主版本判断兼容性，不能写成 find_package(Eigen3 3.4)。
find_package(Eigen3 REQUIRED CONFIG)
find_package(netCDF REQUIRED CONFIG)

find_package(jsoncpp REQUIRED CONFIG)
# Google Test：所有单元测试（含从 check_* 迁移过来的对照测试）都用它。
# conda-forge 的 gtest 提供 GTestConfig.cmake，用 CONFIG 模式。
find_package(GTest REQUIRED CONFIG)
if(TARGET JsonCpp::JsonCpp)
  set(TIEGCM_JSONCPP JsonCpp::JsonCpp)
elseif(TARGET jsoncpp_lib)
  set(TIEGCM_JSONCPP jsoncpp_lib)
else()
  message(FATAL_ERROR "jsoncpp was found, but neither JsonCpp::JsonCpp nor jsoncpp_lib exists.")
endif()

# Intel MKL CMake 包要求在 find_package 之前指定接口。GCC 使用 LP64 与 sequential。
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

add_subdirectory(fortran)
add_subdirectory(src)
add_subdirectory(tests)
