// MPI 测试二进制的 main：MPI 必须在 GoogleTest 之前初始化，
// 且每个 rank 都要跑完整的测试列表（集合通信不能只发生在部分 rank 上）。
// 需要它的测试用 tiegcm_add_gtest(... MAIN mpi_main) 而不是 gtest_main。
#include <gtest/gtest.h>

#include <mpi.h>

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  MPI_Init(&argc, &argv);
  const int result = RUN_ALL_TESTS();
  MPI_Finalize();
  return result;
}
