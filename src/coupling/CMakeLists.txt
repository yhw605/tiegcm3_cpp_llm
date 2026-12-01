find_library(TIEGCM_ESMF esmf_fullylinked REQUIRED)
find_path(TIEGCM_ESMF_INCLUDE ESMC.h REQUIRED)

add_library(tiegcm_coupling STATIC esmf_regrid.cc regrid.cc)
add_library(tiegcm::coupling ALIAS tiegcm_coupling)
target_include_directories(tiegcm_coupling PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(tiegcm_coupling SYSTEM PRIVATE ${TIEGCM_ESMF_INCLUDE})
# ESMF initialization goes through the Fortran single-PET wrapper
# (esmf_single.F90); the C interface does not initialize on its own because the
# default VM under np>1 partitions the grid across PETs. MPI::MPI_CXX allows
# EnsureEsf to call MPI_Init first (unit tests without mpi_main do not
# initialize MPI themselves under mpirun).
target_link_libraries(tiegcm_coupling PUBLIC ${TIEGCM_ESMF} tiegcm::fortran_esmf
  MPI::MPI_CXX)
target_compile_options(tiegcm_coupling PRIVATE -Wall -Wextra -Wpedantic)
