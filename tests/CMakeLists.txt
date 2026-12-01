include(GoogleTest)

# 所有测试都用 Google Test，通过这个 helper 注册。
#
# 用法:
#   tiegcm_add_gtest(<target> <source>... LIBS <link-lib>...
#                    [MAIN <custom-main-source>] [MPI_NP <n>] [LABELS <label>...])
# - 默认链 GTest::gtest_main（无 MPI 的测试）。
# - MPI 测试传 MAIN mpi_main.cc：InitGoogleTest 之后 MPI_Init，保证每个 rank
#   都跑完整测试列表（集合通信不能只发生在部分 rank 上）。
# - MPI_NP 额外登记一条用 mpirun 起 n 个进程的 ctest 入口。gtest_discover_tests
#   只会以 np=1 直接起二进制，任何依赖真实多进程通信的测试都必须靠它才跑得起来
#   （例如诊断晕区交换 ExchangeHalo3d：np=1 时四个守卫全不成立，整个调用是空操作）。
# - 常量、参考数据定位与 NetCDF 工具集中在 test_data.{h,cc}；用到它们的
#   target 把 test_data.cc 一起编进去。缺数据文件时测试用 GTEST_SKIP 跳过。
#
# 例:
#   tiegcm_add_gtest(tiegcm_test_potential test_potential.cc
#                    LIBS tiegcm::electrodynamics)
function(tiegcm_add_gtest name)
  cmake_parse_arguments(ARG "" "" "LIBS;MAIN;MPI_NP;LABELS" ${ARGN})
  add_executable(${name} ${ARG_UNPARSED_ARGUMENTS})
  if(ARG_MAIN)
    target_sources(${name} PRIVATE ${ARG_MAIN})
  else()
    target_link_libraries(${name} PRIVATE GTest::gtest_main)
  endif()
  target_link_libraries(${name} PRIVATE GTest::gtest ${ARG_LIBS})
  target_compile_options(${name} PRIVATE -Wall -Wextra -Wpedantic)
  target_compile_definitions(${name} PRIVATE
    TIEGCM_DEFAULT_TEST_CONFIG="${CMAKE_SOURCE_DIR}/../runs/oneday/tiegcm_1day.json"
    TIEGCM_DEFAULT_WEIMER_COEFFS="$ENV{HOME}/data/TIEGCM-Data/wei05sc.nc"
    TIEGCM_DEFAULT_IGRF_COEFFS="${TIEGCM_IGRF_COEFFS_FILE}"
    TIEGCM_TESTS_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    TIEGCM_TEST_OUTPUT_DIR="${CMAKE_CURRENT_BINARY_DIR}/scratch")
  if(EXISTS "${CMAKE_SOURCE_DIR}/../runs/oneday")
    set(_tiegcm_test_workdir "${CMAKE_SOURCE_DIR}/..")
  else()
    set(_tiegcm_test_workdir "${CMAKE_SOURCE_DIR}")
  endif()
  # config.json 里的历史/源文件路径相对仓库根（与旧 check_* 的运行目录一致）。
  # FIXTURES_SETUP/REQUIRED 保证 np=1 的那一批先跑完：有些用例在 np=1 下把全局
  # 归约值写进 scratch 当参考，np>1 再读回来比，ctest -j 下没有这个次序就会读到
  # 上一次的旧参考。副作用是 np=1 有失败时 np>1 直接跳过——串行基线都不对时，
  # 并行对照没有意义。
  # 注意 WORKING_DIRECTORY 是 gtest_discover_tests 自己的单值选项，不能塞进
  # PROPERTIES，否则 cmake_parse_arguments 会把它从 PROPERTIES 里截走。
  #
  # LABELS 把一条用例从默认那一轮分出去：日常 `ctest -LE slow`，要跑全的或者夜
  # 间跑 `ctest -L slow`，两边是同一套二进制。现在带它的是与 Fortran 的单步对拍
  # （要读几百 MB 的参考历史；-O2 下两条入口分别 7.3 与 12.1 秒，而整套墙钟 34.2 秒）。WP6 的
  # 2880 步整日对拍走同一条路，用 `integration`——见 20 号文档 §7「整日测试必须
  # 与默认套件隔离」。
  set(tiegcm_test_properties FIXTURES_SETUP ${name}_serial)
  if(ARG_LABELS)
    list(APPEND tiegcm_test_properties LABELS "${ARG_LABELS}")
  endif()
  gtest_discover_tests(${name}
    WORKING_DIRECTORY "${_tiegcm_test_workdir}"
    PROPERTIES ${tiegcm_test_properties})
  if(ARG_MPI_NP)
    add_test(NAME ${name}_np${ARG_MPI_NP}
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG}
                     ${ARG_MPI_NP} $<TARGET_FILE:${name}>)
    set_tests_properties(${name}_np${ARG_MPI_NP} PROPERTIES
      WORKING_DIRECTORY "${_tiegcm_test_workdir}"
      FIXTURES_REQUIRED ${name}_serial)
    if(ARG_LABELS)
      # np>1 那条与它自己的串行用例是一套：把串行留在默认轮、把 mpirun 那条分
      # 出去，选法就错了。两条必须一起走。
      set_property(TEST ${name}_np${ARG_MPI_NP} APPEND PROPERTY LABELS
        "${ARG_LABELS}")
    endif()
  endif()
endfunction()

tiegcm_add_gtest(tiegcm_test_smoke test_smoke.cc LIBS tiegcm::electrodynamics)

tiegcm_add_gtest(tiegcm_test_deps
  test_deps.cc
  LIBS MPI::MPI_CXX Eigen3::Eigen ${TIEGCM_JSONCPP} ${TIEGCM_NETCDF} MKL::MKL)

tiegcm_add_gtest(tiegcm_test_numerics test_numerics.cc LIBS tiegcm::numerics)
tiegcm_add_gtest(tiegcm_test_wind test_wind.cc LIBS tiegcm::dynamics)
tiegcm_add_gtest(tiegcm_test_ringfilter test_ringfilter.cc
  LIBS tiegcm::dynamics tiegcm::fortran_ringfilter)
# divrg + swdot + filter_w。整圈环滤波是注入进来的，单进程下就是
# RingFilterAllLatitudes 本身，所以这个测试不需要 MPI；并行一致性由
# test_global_lons 与端到端的 np=1 vs np=16 对照覆盖。
tiegcm_add_gtest(tiegcm_test_swdot test_swdot.cc
  LIBS tiegcm::dynamics tiegcm::fortran_divrg)

# 无外部数据依赖的电动力学/数值检查。
tiegcm_add_gtest(tiegcm_test_heelis test_heelis.cc LIBS tiegcm::electrodynamics)
tiegcm_add_gtest(tiegcm_test_potential test_potential.cc
  LIBS tiegcm::electrodynamics)

# IGRF 系数表：C++ 从官方文件重建的 gb/gv 与 apex.F90::cofrm 写死那张表的输出
# 逐系数比对。换 IGRF 世代时的门禁（参考实现见 cpp/fortran/cofrm_ref.F90）。
tiegcm_add_gtest(tiegcm_test_igrf test_igrf.cc test_data.cc
  LIBS tiegcm::electrodynamics tiegcm::fortran_cofrm tiegcm::test_apexbackend)

# 用共享测试层（一天算例网格 / 常量 / NetCDF 工具）的电动力学测试。
# test_apex 只用其中的系数文件定位（仓库内 pin 的 IGRF 系数）。
# ApexFortranBackend（bind(C) 过渡后端）只活在这里：生产库
# tiegcm_electrodynamics 不含它、不链接 Fortran apex。用它的测试目标
# 显式链这个库，生产二进制保持 Fortran-free。
add_library(tiegcm_test_apexbackend STATIC apex_fortran_backend.cc)
add_library(tiegcm::test_apexbackend ALIAS tiegcm_test_apexbackend)
target_link_libraries(tiegcm_test_apexbackend PUBLIC tiegcm::electrodynamics
  tiegcm::fortran_apex)
target_compile_options(tiegcm_test_apexbackend PRIVATE -Wall -Wextra -Wpedantic)

# WeimerFortranBackend 同模式：生产库不再链接 Fortran weimer，此测试后端
# 只活在 test_weimer 里（§7 wei05sc 断链）。
# Mock HIDRA peer (live MPI coupling test only, never linked into production).
add_executable(mock_hidra mock_hidra.cc)
target_link_libraries(mock_hidra PRIVATE MPI::MPI_CXX)
target_compile_options(mock_hidra PRIVATE -Wall -Wextra -Wpedantic)

add_library(tiegcm_test_weimerbackend STATIC weimer_fortran_backend.cc)
add_library(tiegcm::test_weimerbackend ALIAS tiegcm_test_weimerbackend)
target_link_libraries(tiegcm_test_weimerbackend PUBLIC tiegcm::electrodynamics
  tiegcm::fortran_weimer)
target_compile_options(tiegcm_test_weimerbackend PRIVATE -Wall -Wextra -Wpedantic)

tiegcm_add_gtest(tiegcm_test_apex test_apex.cc test_data.cc
  LIBS tiegcm::electrodynamics tiegcm::fortran_apex_unit
  tiegcm::test_apexbackend)
tiegcm_add_gtest(tiegcm_test_maggrid test_maggrid.cc test_data.cc
  LIBS tiegcm::electrodynamics tiegcm::test_apexbackend)
tiegcm_add_gtest(tiegcm_test_maggeom test_maggeom.cc test_data.cc
  LIBS tiegcm::electrodynamics tiegcm::test_apexbackend)
tiegcm_add_gtest(tiegcm_test_conductivity test_conductivity.cc test_data.cc
  LIBS tiegcm::electrodynamics tiegcm::test_apexbackend)
# lamdas 的逐纬度接线（ComputeIonDrag）。只用一天算例的磁场与一个窄带 State，
# 没有 MPI：lamdas 只循环 lon0:lon1、lat0:lat1，不碰晕区。
tiegcm_add_gtest(tiegcm_test_ion_drag test_ion_drag.cc test_data.cc
  LIBS tiegcm::electrodynamics tiegcm::test_apexbackend ${TIEGCM_NETCDF})
# qinite、elden 与 comp_n2d（WP3-3 / WP4-1）。合成气柱 + 解析闭式，不需要源历史
# 也没有 MPI：这几个子程序都只循环 lon0:lon1、lat0:lat1，comp_n2d 只往
# MinorSpeciesData 里写源汇，交换与求解都在 minor 那一侧。
tiegcm_add_gtest(tiegcm_test_chemistry test_chemistry.cc test_data.cc
  LIBS tiegcm::composition ${TIEGCM_NETCDF})
# aurora 的非 AMIE 分支。字面量钉 aurora_cons 与 aion；5° 网格上 |glat|<30°
# 不加电离，qteaur 则每个纬度都写。要跟 heelis 的 theta0/phid 对一下，所以
# 同时链 electrodynamics。
tiegcm_add_gtest(tiegcm_test_aurora test_aurora.cc
  LIBS tiegcm::composition tiegcm::electrodynamics)
# oplus（WP3-4a）。粗网格解析位形 + 闭式期望：六个子程序各自的下标范围、两个边界
# 条件的折叠关系、Shapiro 与 Δt 随子步数的改尺度、三对角解与系数的一致性。磁场的
# 八个数按解析常数手填，所以这里不需要 apxparm/magdyn。它内部要换晕区与周期列
# （dvb 的 mp_periodic_f2d、bdotu 的极区行），所以得走 MPI main；np=1 与 np=16 的
# 一致性由 GlobalSumsMatchTheSerialRun 判，端到端那条仍在 test_temperature。
tiegcm_add_gtest(tiegcm_test_oplus test_oplus.cc test_data.cc MAIN mpi_main.cc
  MPI_NP 16 LIBS MPI::MPI_CXX tiegcm::composition ${TIEGCM_NETCDF})
# minor（WP4-1）。同一套粗网格解析位形，判的是四个驱动（prod、loss、lbc 的 C、
# ubc）各自的落点、零驱动时恰好钳到 1e-12、解对产生的线性、时间平滑的权重，以及
# 「物种读 itp、omega 读 itc、只写 itc 的内部列」这两条时间层/写入范围红线。它要
# 换周期列与晕区，还要整圈经度的环滤波，所以也走 MPI main，np=1 与 np=16 都登记。
tiegcm_add_gtest(tiegcm_test_minor test_minor.cc test_data.cc MAIN mpi_main.cc
  MPI_NP 16 LIBS MPI::MPI_CXX tiegcm::composition ${TIEGCM_NETCDF})
# comp（WP5-2）的 3×3 块三对角主成分求解器。判的是扫描本身（拿装配好的块系数拼
# 稠密矩阵用 Eigen 另解一遍，偶/奇两种换槽次数都判）、氦「解了但步末被钳回
# pshelb」、两处名义输入其实没被读（tn 的顶层、形参表里的 xnmbar）、写入范围与
# 时间层（氦的整数组钳位是唯一例外）、非负下限用的是 1e-9 而不是 minor 的 1e-12、
# 时间平滑的两个权重，以及 filter_o2o 的三次调用与 order 1。它要换周期列与晕区、
# 还要整圈经度的环滤波，所以也走 MPI main，np=1 与 np=16 都登记。
tiegcm_add_gtest(tiegcm_test_major test_major.cc test_data.cc MAIN mpi_main.cc
  MPI_NP 16 LIBS MPI::MPI_CXX Eigen3::Eigen tiegcm::composition
  ${TIEGCM_NETCDF})

# WP3-3/WP3-4a 的成本计量：同一份源场上量「中性温度整步 / qinite / elden / oplus
# 一整步」。故意不登记成 ctest 用例——计时随机器负载漂移，写成断言就会 flaky。手动
# 跑（仓库根目录）：
#   ./cpp/build/tests/tiegcm_bench_step runs/oneday/tiegcm_1day.json
# oplus 那一段要 driver 的 SampleOplusMagnetic 与 mag_setup.h 的 magdyn 装配，所以
# 这里连的是 driver 而不是只有 composition。
add_executable(tiegcm_bench_step bench_step.cc)
target_link_libraries(tiegcm_bench_step PRIVATE MPI::MPI_CXX
                        tiegcm::driver tiegcm::composition tiegcm::io
                        tiegcm::test_apexbackend ${TIEGCM_NETCDF})
target_compile_options(tiegcm_bench_step PRIVATE -Wall -Wextra -Wpedantic)
# 发电机链的任意进程数基准（不进 ctest）：
#   mpirun -np 16 ./cpp/build-o2/tests/tiegcm_bench_dynamo runs/oneday/tiegcm_1day_dynamo24h.json
add_executable(tiegcm_bench_dynamo bench_dynamo.cc)
target_link_libraries(tiegcm_bench_dynamo PRIVATE MPI::MPI_CXX
                        tiegcm::driver tiegcm::io tiegcm::test_apexbackend
                        ${TIEGCM_NETCDF})
target_compile_options(tiegcm_bench_dynamo PRIVATE -Wall -Wextra -Wpedantic)
tiegcm_add_gtest(tiegcm_test_weimer test_weimer.cc test_data.cc
  LIBS tiegcm::electrodynamics tiegcm::test_weimerbackend)
tiegcm_add_gtest(tiegcm_test_stencils test_stencils.cc test_data.cc
  LIBS tiegcm::electrodynamics tiegcm::fortran_stencils)
tiegcm_add_gtest(tiegcm_test_integrals test_integrals.cc test_data.cc
  LIBS tiegcm::electrodynamics tiegcm::fortran_integrals)
tiegcm_add_gtest(tiegcm_test_efield test_efield.cc test_data.cc
  LIBS tiegcm::electrodynamics tiegcm::fortran_efield)
tiegcm_add_gtest(tiegcm_test_pthreed test_pthreed.cc test_data.cc
  LIBS tiegcm::electrodynamics tiegcm::fortran_efield)
tiegcm_add_gtest(tiegcm_test_pdynamo test_pdynamo.cc test_data.cc
  LIBS tiegcm::electrodynamics)
tiegcm_add_gtest(tiegcm_test_current test_current.cc
  LIBS tiegcm::electrodynamics)
tiegcm_add_gtest(tiegcm_test_magpres test_magpres.cc
  LIBS tiegcm::electrodynamics)
tiegcm_add_gtest(tiegcm_test_regrid test_regrid.cc
  LIBS tiegcm::electrodynamics)
tiegcm_add_gtest(tiegcm_test_dynamo_coupling test_dynamo_coupling.cc
  MAIN mpi_main.cc MPI_NP 16
  LIBS MPI::MPI_CXX tiegcm::electrodynamics)
tiegcm_add_gtest(tiegcm_test_forcing test_forcing.cc test_data.cc
  LIBS tiegcm::forcing tiegcm::core tiegcm::fortran_tide_unit)
tiegcm_add_gtest(tiegcm_test_amie test_amie.cc
  LIBS tiegcm::forcing)
tiegcm_add_gtest(tiegcm_test_mage_import test_mage_import.cc
  LIBS tiegcm::forcing)
tiegcm_add_gtest(tiegcm_test_mage_oneway test_mage_oneway.cc
  LIBS tiegcm::forcing)
tiegcm_add_gtest(tiegcm_test_mage_handshake test_mage_handshake.cc
  MAIN mpi_main.cc MPI_NP 3
  LIBS MPI::MPI_CXX tiegcm::parallel tiegcm::forcing)
tiegcm_add_gtest(tiegcm_test_laplacian test_laplacian.cc
  LIBS tiegcm::composition tiegcm::fortran_fft)
tiegcm_add_gtest(tiegcm_test_driver test_driver.cc test_data.cc
  MAIN mpi_main.cc
  LIBS MPI::MPI_CXX tiegcm::driver)

# 需要 config.json 与 runs/oneday 参考文件的对照测试。
tiegcm_add_gtest(tiegcm_test_grid test_grid.cc test_data.cc
  LIBS tiegcm::core ${TIEGCM_NETCDF})
# Input 的 physics 段。只用 ScratchDir 里的临时 JSON，不依赖参考数据是否齐备。
tiegcm_add_gtest(tiegcm_test_input test_input.cc test_data.cc
  LIBS tiegcm::core ${TIEGCM_NETCDF})
# 读源场。DisabledSwitchesSuppressTheirSourceVariables 断的是「整块」——晕区与
# 另一个时间层也算，而晕区的归属只在 np=16 才不是平凡情形。
tiegcm_add_gtest(tiegcm_test_read test_read.cc test_data.cc MAIN mpi_main.cc
  MPI_NP 16 LIBS MPI::MPI_CXX tiegcm::io tiegcm::composition
  ${TIEGCM_NETCDF})
# 写主历史。np=16 那一档是必需的：写出方的 gather（0 号秩收齐整圈、其余秩各发自己
# 的条带）在 np=1 下只是「发给自己都不做」，多秩路径从未被跑过。
tiegcm_add_gtest(tiegcm_test_write test_write.cc test_data.cc MAIN mpi_main.cc
  MPI_NP 16 LIBS MPI::MPI_CXX tiegcm::io tiegcm::driver ${TIEGCM_NETCDF})
# 写次历史：注册表、WN/TEC 两个现算诊断的列式重述、float32 与哨兵透传、
# 「已知但没有生产者就不定义」。np16 那一档同样是必需的：二维量（TEC）的收包
# 与带层量的收包是两条不同的分支，np=1 下两条都不执行。
tiegcm_add_gtest(tiegcm_test_secondary test_secondary.cc test_data.cc
  MAIN mpi_main.cc MPI_NP 16
  LIBS MPI::MPI_CXX tiegcm::core tiegcm::io ${TIEGCM_NETCDF})
# 整日 2880 步对拍：一次完整运行，挂 integration，只在 -O2 目录里真跑（-O0 下
# 几个小时，没有 __OPTIMIZE__ 时用例自身 SKIP）。np=1 的发现条目也 SKIP——固定
# 16 进程与 Fortran 基准一致。运行：ctest --test-dir cpp/build-o2 -L integration
tiegcm_add_gtest(tiegcm_test_day test_day.cc test_data.cc
  MAIN mpi_main.cc MPI_NP 16 LABELS integration
  LIBS MPI::MPI_CXX tiegcm::driver tiegcm::io ${TIEGCM_NETCDF}
       ${TIEGCM_JSONCPP})
tiegcm_add_gtest(tiegcm_test_temperature test_temperature.cc test_data.cc
  MAIN mpi_main.cc MPI_NP 16
  LIBS MPI::MPI_CXX tiegcm::driver tiegcm::io tiegcm::test_apexbackend
  ${TIEGCM_NETCDF})

# 诊断晕区交换。np=1 只检验守卫是空操作，真正的搬运要到 np=16 才走到。
tiegcm_add_gtest(tiegcm_test_diag_halo test_diag_halo.cc test_data.cc
  MAIN mpi_main.cc MPI_NP 16
  LIBS MPI::MPI_CXX tiegcm::parallel ${TIEGCM_NETCDF})

# 整圈经度的收集与散回（ringfilter 的通信前提）。np=1 下两个函数都是空操作，
# 搬运本身同样只在 np=16 才走到。
tiegcm_add_gtest(tiegcm_test_global_lons test_global_lons.cc test_data.cc
  MAIN mpi_main.cc MPI_NP 16
  LIBS MPI::MPI_CXX tiegcm::parallel ${TIEGCM_NETCDF})

# 与 Fortran 的单步对拍（E=0 降级配置）。需要 runs/oneday/ref1_sech_noE.nc，
# 缺文件时用例自己 GTEST_SKIP。产出见 runs/oneday/run_1step_noE.sh。
# 它要读几百 MB 的参考历史，是全套里最贵的一条，所以打上 slow：改内核时的内循环
# 用 `ctest -LE slow`，交付前必须跑不带过滤的 `ctest`。
tiegcm_add_gtest(tiegcm_test_fortran_reference test_fortran_reference.cc test_data.cc
  MAIN mpi_main.cc MPI_NP 16 LABELS slow
  LIBS MPI::MPI_CXX tiegcm::driver tiegcm::io tiegcm::forcing
  tiegcm::test_apexbackend ${TIEGCM_NETCDF})
