add_subdirectory(core)
add_subdirectory(parallel)
add_subdirectory(io)
add_subdirectory(driver)
add_subdirectory(dynamics)
add_subdirectory(composition)
add_subdirectory(coupling)
add_subdirectory(electrodynamics)
add_subdirectory(numerics)
add_subdirectory(forcing)

add_library(tiegcm INTERFACE)
add_library(tiegcm::tiegcm ALIAS tiegcm)
target_link_libraries(tiegcm INTERFACE
  tiegcm::core
  tiegcm::parallel
  tiegcm::io
  tiegcm::driver
  tiegcm::dynamics
  tiegcm::composition
  tiegcm::electrodynamics
  tiegcm::numerics
  tiegcm::forcing
  tiegcm::coupling
)

# 可执行入口：读 JSON、按 RunModel 装配并跑主循环。用法见 docs/zh/20 号 §7。
add_executable(tiegcm_cpp main.cc)
target_link_libraries(tiegcm_cpp PRIVATE tiegcm::tiegcm MPI::MPI_CXX
  ${TIEGCM_NETCDF})
target_compile_options(tiegcm_cpp PRIVATE -Wall -Wextra -Wpedantic)

# check_* 手写对照程序已全部迁移到 cpp/tests/ 的 GoogleTest（见 tests/CMakeLists.txt）。
