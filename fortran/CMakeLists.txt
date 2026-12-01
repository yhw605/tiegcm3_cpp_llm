# apex 过渡后端。apex.F90 是本目录自己维护的拷贝（原样取自 tiegcm/src/apex.F90，
# 只加磁场系数注入口，见该文件头部说明）；tiegcm/src 下的原版 Fortran 模型零改动。
# -fdefault-real-8 让 Fortran 的 real 为 8 字节，与 C++ double / real(c_double)
# 同 kind，可直接互操作（对应原 ifx -r8）。
add_library(tiegcm_fortran_apex STATIC
  apex.F90
  apex_bind.F90
)
add_library(tiegcm::fortran_apex ALIAS tiegcm_fortran_apex)
set_target_properties(tiegcm_fortran_apex PROPERTIES
  Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mod"
  POSITION_INDEPENDENT_CODE ON
)
target_compile_options(tiegcm_fortran_apex PRIVATE
  -O2 -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none
)

# ESMF 单 PET 初始化包装：ESMF 的 C 接口要求整网格在本 PET，np>1 时默认 VM
# 会把网格切开。包装在 MPI 已初始化时用 MPI_COMM_SELF 初始化 ESMF（每 rank
# 一份独立的单 PET 环境），细节见 esmf_single.F90。
find_package(MPI REQUIRED COMPONENTS Fortran)
find_path(TIEGCM_ESMF_MOD esmf.mod PATHS "$ENV{CONDA_PREFIX}/mod" REQUIRED)
find_library(TIEGCM_ESMF_F90LIB esmf_fullylinked REQUIRED)
add_library(tiegcm_fortran_esmf STATIC
  esmf_single.F90
)
add_library(tiegcm::fortran_esmf ALIAS tiegcm_fortran_esmf)
set_target_properties(tiegcm_fortran_esmf PROPERTIES
  POSITION_INDEPENDENT_CODE ON
)
target_include_directories(tiegcm_fortran_esmf PRIVATE
  "${TIEGCM_ESMF_MOD}" "$ENV{CONDA_PREFIX}/include"
)
target_link_libraries(tiegcm_fortran_esmf PRIVATE
  MPI::MPI_Fortran "${TIEGCM_ESMF_F90LIB}"
)
# esmf.mod 按默认 real(4)/默认整数编译，包装里只用整数与逻辑参数，不跟
# -fdefault-real-8，避免接口 kind 不匹配。
target_compile_options(tiegcm_fortran_esmf PRIVATE
  -O2 -ffree-line-length-none
)

# cofrm 参考实现：把 apex::cofrm 写死的 IGRF 表插值出的 gb/gv 暴露给 C++。
# 与 fortran_apex 共用 mod 目录（cofrm_ref.F90 要 use apex）。只被 test_igrf 链。
add_library(tiegcm_fortran_cofrm STATIC
  cofrm_ref.F90
)
add_library(tiegcm::fortran_cofrm ALIAS tiegcm_fortran_cofrm)
set_target_properties(tiegcm_fortran_cofrm PROPERTIES
  Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mod"
  POSITION_INDEPENDENT_CODE ON
)
target_include_directories(tiegcm_fortran_cofrm PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/mod")
target_link_libraries(tiegcm_fortran_cofrm PRIVATE tiegcm_fortran_apex)
target_compile_options(tiegcm_fortran_cofrm PRIVATE
  -O2 -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none
)

# Weimer 2005 参考实现：wei05sc.F 计算核心的自足拷贝（去掉 TIEGCM 模块依赖），
# 系数经 bind(C) 从 C++（已读的 NetCDF 原始字节）注入。用于验证 C++ Weimer 移植。
add_library(tiegcm_fortran_weimer STATIC
  wei05sc_ref.F90
)
add_library(tiegcm::fortran_weimer ALIAS tiegcm_fortran_weimer)
set_target_properties(tiegcm_fortran_weimer PROPERTIES
  Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mod"
  POSITION_INDEPENDENT_CODE ON
)
target_compile_options(tiegcm_fortran_weimer PRIVATE
  -O2 -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none
)

# pdynamo 系数装配链参考实现：stencils/htrpex/cnmmod/edges/divide/stenmd + colath
# 的自足拷贝（去掉 pdynamo_module/cons_module/aurora_module/mpi 依赖），输入经
# bind(C) 从 C++ 注入。只装配最细网格 cofum/c0rhs。用于验证 C++ 8i 移植。
add_library(tiegcm_fortran_stencils STATIC
  stencils_ref.F90
)
add_library(tiegcm::fortran_stencils ALIAS tiegcm_fortran_stencils)
set_target_properties(tiegcm_fortran_stencils PROPERTIES
  Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mod"
  POSITION_INDEPENDENT_CODE ON
)
target_compile_options(tiegcm_fortran_stencils PRIVATE
  -O2 -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none
)

# pdynamo 场线积分链参考实现：fieldline_integrals + complete_integrals 的自足拷贝
# （去掉 pdynamo_module/cons_module/mpi/ESMF 依赖，MPI 取数/折叠串行化为直接索引），
# 输入经 bind(C) 从 C++ 注入。用于验证 C++ 8i-3 移植。
add_library(tiegcm_fortran_integrals STATIC
  integrals_ref.F90
)
add_library(tiegcm::fortran_integrals ALIAS tiegcm_fortran_integrals)
set_target_properties(tiegcm_fortran_integrals PROPERTIES
  Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mod"
  POSITION_INDEPENDENT_CODE ON
)
target_compile_options(tiegcm_fortran_integrals PRIVATE
  -O2 -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none
)

# pdynamo 电场参考实现：pthreed 2D 电场 + pefield 3D 电场（8i-5）、以及 pthreed
# 场线垂直插值（8i-6，复用 efield_ref 的 efield2d_core）的自足拷贝（去掉
# pdynamo_module/cons_module/mpi/ESMF 依赖，MPI 晕点/取数串行化为直接索引），
# 输入经 bind(C) 从 C++ 注入。用于验证 C++ 8i-5/8i-6 移植。
add_library(tiegcm_fortran_efield STATIC
  efield_ref.F90
  pthreed_ref.F90
)
add_library(tiegcm::fortran_efield ALIAS tiegcm_fortran_efield)
set_target_properties(tiegcm_fortran_efield PROPERTIES
  Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mod"
  POSITION_INDEPENDENT_CODE ON
)
target_compile_options(tiegcm_fortran_efield PRIVATE
  -O2 -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none
)

# ringfilter 参考实现：ringfilter.F 的自足拷贝（去掉 params_module/cons_module
# 依赖，nlon/nlat/dlamda/nlat_filter/chunk_array 经 bind(C) 注入，数组布局换成
# 层最快以对齐 Field<3> 的固定纬度切片）。用于验证 C++ WP2a 移植。
add_library(tiegcm_fortran_ringfilter STATIC
  ringfilter_ref.F90
)
add_library(tiegcm::fortran_ringfilter ALIAS tiegcm_fortran_ringfilter)
set_target_properties(tiegcm_fortran_ringfilter PROPERTIES
  Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mod"
  POSITION_INDEPENDENT_CODE ON
)
target_compile_options(tiegcm_fortran_ringfilter PRIVATE
  -O2 -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none
)

# divrg 参考实现：divrg.F 的自足拷贝（去掉 cons_module/params_module 依赖，
# nlonp4 与四个差分系数、racs(lat) 经 bind(C) 注入，un/vc/w 换成层最快的
# assumed-size 数组以对齐 Field 的固定时间层切片）。用于验证 C++ WP2c 移植。
add_library(tiegcm_fortran_divrg STATIC
  divrg_ref.F90
)
add_library(tiegcm::fortran_divrg ALIAS tiegcm_fortran_divrg)
set_target_properties(tiegcm_fortran_divrg PROPERTIES
  Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mod"
  POSITION_INDEPENDENT_CODE ON
)
target_compile_options(tiegcm_fortran_divrg PRIVATE
  -O2 -fdefault-real-8 -fdefault-double-8 -ffree-line-length-none
)

# 氦的水平拉普拉斯用的 ECMWF fft99（源文件里入口叫 fft999/set999）。
# fft9.F 是 tiegcm/src/fft9.F 的拷贝，只把 SET999 的 shutdown 换成 stop。
add_library(tiegcm_fortran_fft STATIC
  fft9.F
  fft_bind.F90
  laplacian_ref.F90
)
add_library(tiegcm::fortran_fft ALIAS tiegcm_fortran_fft)
set_target_properties(tiegcm_fortran_fft PROPERTIES
  Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mod"
  POSITION_INDEPENDENT_CODE ON
)
target_compile_options(tiegcm_fortran_fft PRIVATE
  -O2 -fdefault-real-8 -fdefault-double-8
  -ffixed-line-length-none -ffree-line-length-none
)

# geopack 与 dates 是 tiegcm/src 里 GAMERA 才编译的原文件，这里不改它们，只加
# -DGAMERA。oneway 的地理到 SM 旋转和 MJD 换算走这两份，不在 C++ 里重抄 IGRF 表。
add_library(tiegcm_fortran_geopack STATIC
  "${CMAKE_SOURCE_DIR}/../tiegcm/src/geopack.F"
  "${CMAKE_SOURCE_DIR}/../tiegcm/src/dates.F"
  geopack_bind.F90
)
add_library(tiegcm::fortran_geopack ALIAS tiegcm_fortran_geopack)
set_target_properties(tiegcm_fortran_geopack PROPERTIES
  Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mod"
  POSITION_INDEPENDENT_CODE ON
)
target_include_directories(tiegcm_fortran_geopack PUBLIC
  "${CMAKE_CURRENT_BINARY_DIR}/mod")
target_compile_options(tiegcm_fortran_geopack PRIVATE
  -O2 -fdefault-real-8 -fdefault-double-8 -DGAMERA
  -ffixed-line-length-none -ffree-line-length-none
)

# apex 单元差分测试的 bind：feldg/dipapx/convrt/gd2cart/itrace/fndapx/intrp/
# adpl/gradxyzv/grapxyzv/gradlpv/basevec/gm2gc/q2g 的状态显式版入口。
# 只链给测试，生产构建不调（生产走 apex_math.{h,cc}）。
add_library(tiegcm_fortran_apex_unit STATIC
  apex_unit_bind.F90
)
add_library(tiegcm::fortran_apex_unit ALIAS tiegcm_fortran_apex_unit)
set_target_properties(tiegcm_fortran_apex_unit PROPERTIES
  Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mod"
  POSITION_INDEPENDENT_CODE ON
)
target_include_directories(tiegcm_fortran_apex_unit PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/mod")
target_link_libraries(tiegcm_fortran_apex_unit PRIVATE tiegcm_fortran_apex)
target_compile_options(tiegcm_fortran_apex_unit PRIVATE
  -O2 -fdefault-real-8 -fdefault-double-8
  -ffixed-line-length-none -ffree-line-length-none
)

# tide/Hough 单元差分测试的 bind：alfk/lfpt 引 tiegcm/src/sphpac.F 原文件
# （无模块依赖，可直接编）。bndry 整链走一步参考对照。只链给测试。
add_library(tiegcm_fortran_tide_unit STATIC
  "${CMAKE_SOURCE_DIR}/../tiegcm/src/sphpac.F"
  tide_unit_bind.F90
)
add_library(tiegcm::fortran_tide_unit ALIAS tiegcm_fortran_tide_unit)
set_target_properties(tiegcm_fortran_tide_unit PROPERTIES
  Fortran_MODULE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/mod"
  POSITION_INDEPENDENT_CODE ON
)
target_compile_options(tiegcm_fortran_tide_unit PRIVATE
  -O2 -fdefault-real-8 -fdefault-double-8
  -ffixed-line-length-none -ffree-line-length-none
)
