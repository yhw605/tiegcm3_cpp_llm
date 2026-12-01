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

# Executable entry point: reads JSON, assembles via RunModel, and runs the main loop. See docs/zh/20 §7 for usage.
add_executable(tiegcm_cpp main.cc)
target_link_libraries(tiegcm_cpp PRIVATE tiegcm::tiegcm MPI::MPI_CXX
  ${TIEGCM_NETCDF})
target_compile_options(tiegcm_cpp PRIVATE -Wall -Wextra -Wpedantic)

# Handwritten check_* reference drivers have all been migrated to GoogleTest under cpp/tests/ (see tests/CMakeLists.txt).
