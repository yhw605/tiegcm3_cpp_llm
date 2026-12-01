// main for MPI test binaries: MPI must be initialized before GoogleTest,
// and every rank must run the full test list (collective communication cannot
// occur on only a subset of ranks). Tests requiring this use
// tiegcm_add_gtest(... MAIN mpi_main) instead of gtest_main.
#include <gtest/gtest.h>

#include <mpi.h>

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  MPI_Init(&argc, &argv);
  const int result = RUN_ALL_TESTS();
  MPI_Finalize();
  return result;
}
