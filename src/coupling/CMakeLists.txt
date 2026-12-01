find_library(TIEGCM_ESMF esmf_fullylinked REQUIRED)
find_path(TIEGCM_ESMF_INCLUDE ESMC.h REQUIRED)

add_library(tiegcm_coupling STATIC esmf_regrid.cc regrid.cc)
add_library(tiegcm::coupling ALIAS tiegcm_coupling)
target_include_directories(tiegcm_coupling PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(tiegcm_coupling SYSTEM PRIVATE ${TIEGCM_ESMF_INCLUDE})
# ESMF 的初始化走 fortran 侧的单 PET 包装（esmf_single.F90），C 接口不自己
# 初始化：np>1 时默认 VM 会把网格按 PET 切分。MPI::MPI_CXX 供 EnsureEsf 先补
# MPI_Init（无 mpi_main 的单测在 mpirun 下不会自己初始化 MPI）。
target_link_libraries(tiegcm_coupling PUBLIC ${TIEGCM_ESMF} tiegcm::fortran_esmf
  MPI::MPI_CXX)
target_compile_options(tiegcm_coupling PRIVATE -Wall -Wextra -Wpedantic)
