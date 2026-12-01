// Link probe tests: verify Eigen, jsoncpp, NetCDF-C, MPI, and MKL compile and
// link. Runs no model computation; only confirms NetCDF is built with MPI-IO
// rather than serial.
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

  // Take address of parallel create: fails to link against a serial build.
  const auto create_par = nc_create_par;
  EXPECT_NE(create_par, nullptr);
}

TEST(Dependencies, MpiIsAvailable) {
  // MPI test binaries call MPI_Init in tests/mpi_main.cc; this uses gtest_main
  // so MPI is not yet initialized -- just verify MPI links and can init/finalize.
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
