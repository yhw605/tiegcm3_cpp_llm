// Compare grid/coordinates against primary and secondary history file dimensions,
// coordinates, variables, and mtime. Requires config.json and the referenced history NetCDFs; skips if any file is missing.
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "field.h"
#include "grid.h"
#include "input.h"
#include "model_time.h"
#include "state.h"
#include "test_data.h"

namespace {

using tiegcm::testing::ConfigAvailable;
using tiegcm::testing::ConfigPath;
using tiegcm::testing::DimensionLength;
using tiegcm::testing::kCoordinateTolerance;
using tiegcm::testing::LoadTestInput;
using tiegcm::testing::NetcdfFile;
using tiegcm::testing::ReadDoubleVariable;
using tiegcm::testing::ReadIntVariable;
using tiegcm::testing::VariableId;

// Open config and both histories; GTEST_SKIP if any is missing.
class HistoryFixture : public ::testing::Test {
 protected:
  void SetUp() override {
    if (!ConfigAvailable()) {
      GTEST_SKIP() << "缺少 " << ConfigPath();
    }
    auto loaded = LoadTestInput();
    ASSERT_TRUE(loaded.has_value()) << loaded.error();
    input_ = std::move(*loaded);
    primary_ = std::make_unique<NetcdfFile>(input_.primary.output);
    secondary_ = std::make_unique<NetcdfFile>(input_.secondary.output);
    if (!primary_->Ok()) GTEST_SKIP() << primary_->Error();
    if (!secondary_->Ok()) GTEST_SKIP() << secondary_->Error();
  }

  // Compare coordinates pointwise against Grid within kCoordinateTolerance; assert and return max deviation.
  template <typename ExpectedAt>
  void ExpectCoordinate(const NetcdfFile& file, const char* name, int count,
                        ExpectedAt expected_at) {
    ASSERT_GE(VariableId(file, name), 0) << "缺少坐标 " << name;
    auto values = ReadDoubleVariable(file, name);
    ASSERT_TRUE(values.has_value()) << "无法读取坐标 " << name;
    ASSERT_EQ(values->size(), static_cast<std::size_t>(count));
    double max_abs = 0.0;
    for (int i = 1; i <= count; ++i) {
      const double error = std::fabs(
          expected_at(i) - (*values)[static_cast<std::size_t>(i - 1)]);
      max_abs = std::max(max_abs, error);
      if (error > kCoordinateTolerance) {
        EXPECT_LT(error, kCoordinateTolerance)
            << name << "[" << i << "]: 期望 " << expected_at(i) << "，文件 "
            << (*values)[static_cast<std::size_t>(i - 1)];
      }
    }
    EXPECT_LT(max_abs, kCoordinateTolerance);
  }

  void ExpectDimension(const NetcdfFile& file, const char* name, int expected,
                       bool required) {
    size_t length = 0;
    if (!DimensionLength(file, name, &length)) {
      if (required) ADD_FAILURE() << "缺少维度 " << name;
      return;
    }
    EXPECT_EQ(static_cast<int>(length), expected)
        << name << " 长度: 期望 " << expected << "，文件 " << length;
  }

  tiegcm::Input input_;
  std::unique_ptr<NetcdfFile> primary_;
  std::unique_ptr<NetcdfFile> secondary_;
};

TEST_F(HistoryFixture, StateAllocationIsZeroInitialized) {
  const tiegcm::Grid& grid = input_.grid;
  tiegcm::State state(grid);
  EXPECT_DOUBLE_EQ(state.tn(1, -1, -1, state.itp), 0.0);
  EXPECT_DOUBLE_EQ(
      state.tn(grid.Nlevp1(), grid.Nlon() + 6, grid.Nlat() + 2, state.itc), 0.0)
      << "State 分配后远离原点的元素也应为 0";
}

TEST_F(HistoryFixture, PrimaryDimensionsMatchGrid) {
  const tiegcm::Grid& grid = input_.grid;
  ExpectDimension(*primary_, "lon", grid.Nlon(), true);
  ExpectDimension(*primary_, "lat", grid.Nlat(), true);
  ExpectDimension(*primary_, "lev", grid.Nlevp1(), true);
  ExpectDimension(*primary_, "ilev", grid.Nlevp1(), true);
  // Magnetic dimensions are optional: if present, they must equal the grid's magnetic values.
  ExpectDimension(*primary_, "mlon", grid.Nmlonp1(), false);
  ExpectDimension(*primary_, "mlat", grid.Nmlat(), false);
  ExpectDimension(*primary_, "mlev", grid.Nmlevp1(), false);
}

TEST_F(HistoryFixture, PrimaryCoordinatesMatchGrid) {
  const tiegcm::Grid& grid = input_.grid;
  ExpectCoordinate(*primary_, "lon", grid.Nlon(),
                   [&](int i) { return grid.Glon(i); });
  ExpectCoordinate(*primary_, "lat", grid.Nlat(),
                   [&](int j) { return grid.Glat(j); });
  ExpectCoordinate(*primary_, "lev", grid.Nlevp1(),
                   [&](int k) { return grid.Zpmid(k); });
  ExpectCoordinate(*primary_, "ilev", grid.Nlevp1(),
                   [&](int k) { return grid.Zpint(k); });
}

TEST_F(HistoryFixture, PrimaryContainsCoreForecastFields) {
  for (const char* name : {"TN", "UN", "VN", "O2", "O1", "OP"}) {
    EXPECT_GE(VariableId(*primary_, name), 0) << "主历史缺少变量 " << name;
  }
}

TEST_F(HistoryFixture, PrimaryMtimeMatchesStart) {
  const tiegcm::ModelTime& start = input_.primary.series.front().start;
  const std::vector<int> values = [&] {
    auto v = ReadIntVariable(*primary_, "mtime");
    EXPECT_TRUE(v.has_value()) << v.error();
    return v.value_or(std::vector<int>{});
  }();
  ASSERT_GE(values.size(), 4u) << "mtime 第一帧不完整";
  EXPECT_EQ(values[0], start.day);
  EXPECT_EQ(values[1], start.hour);
  EXPECT_EQ(values[2], start.minute);
  EXPECT_EQ(values[3], start.second);
}

TEST_F(HistoryFixture, SecondaryContainsDeclaredFields) {
  for (const std::string& name : input_.secondary.fields) {
    EXPECT_GE(VariableId(*secondary_, name), 0) << "副历史缺少变量 " << name;
  }
}

TEST(FieldBounds, DebugBuildAbortsOnOutOfRangeIndex) {
#ifndef NDEBUG
  tiegcm::Field<3> field({1, -1, -1}, {2, 2, 2});
  EXPECT_DEATH((void)field(1, 3, 0), "");
  EXPECT_DEATH((void)field(1, 0, -2), "");
#else
  GTEST_SKIP() << "只在 Debug 构建生效";
#endif
}

}  // namespace
