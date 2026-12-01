// 链接探测测试：Eigen、jsoncpp、NetCDF-C、MPI、MKL 能编译链接。
// 不包含模式计算，只确认链上的是带 MPI-IO 的 NetCDF 而非串行构建。
#include <gtest/gtest.h>

#include <json/json.h>
#include <mkl.h>
#include <mpi.h>
#include <netcdf.h>
#include <netcdf_par.h>

#include <Eigen/Core>

#include <string>

TEST(Dependencies, EigenLinksAndComputes) {
  const Eigen::Matrix<double, 3, 3> a = Eigen::Matrix<double, 3, 3>::Identity();
  EXPECT_DOUBLE_EQ(a(0, 0), 1.0);
}

TEST(Dependencies, JsonCppLinksAndParses) {
  Json::Value root(Json::objectValue);
  root["dlat_deg"] = 2.5;
  EXPECT_DOUBLE_EQ(root["dlat_deg"].asDouble(), 2.5);
}

TEST(Dependencies, ParallelNetcdfIsOnTheLink) {
  const char* version = nc_inq_libvers();
  ASSERT_NE(version, nullptr);
  EXPECT_GT(std::string(version).size(), 0u);

  // 取并行创建函数的地址：串行构建上这一步就链接不过。
  const auto create_par = nc_create_par;
  EXPECT_NE(create_par, nullptr);
}

TEST(Dependencies, MpiIsAvailable) {
  // MPI 类测试二进制由 tests/mpi_main.cc 统一 MPI_Init；这里用 gtest_main，
  // MPI 尚未初始化，只能确认链上 MPI 并能完成一次初始化/终结。
  int initialized = 0;
  ASSERT_EQ(MPI_Initialized(&initialized), MPI_SUCCESS);
  if (initialized != 0) {
    GTEST_SKIP() << "已由外层 MPI_Init 初始化，跳过重复初始化";
  }
  ASSERT_EQ(MPI_Init(nullptr, nullptr), MPI_SUCCESS);

  int rank = -1;
  int size = 0;
  ASSERT_EQ(MPI_Comm_rank(MPI_COMM_WORLD, &rank), MPI_SUCCESS);
  ASSERT_EQ(MPI_Comm_size(MPI_COMM_WORLD, &size), MPI_SUCCESS);
  EXPECT_GE(rank, 0);
  EXPECT_GE(size, 1);

  ASSERT_EQ(MPI_Finalize(), MPI_SUCCESS);
}

TEST(Dependencies, MklCblasScales) {
  const MKL_INT n = 1;
  double x = 2.0;
  cblas_dscal(n, 0.5, &x, 1);
  EXPECT_DOUBLE_EQ(x, 1.0);
}
