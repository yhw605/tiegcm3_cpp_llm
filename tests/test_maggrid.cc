// cons.F consdyn magnetic grid, apex sunloc, and Heelis potential on the real magnetic grid.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "apex.h"
#include "grid.h"
#include "heelis.h"
#include "mag_grid.h"
#include "test_data.h"

namespace {

using tiegcm::testing::kPi;
using tiegcm::testing::kRtd;

constexpr double kAngleTolerance = 1.0e-12;

class MagneticGridTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto grid = tiegcm::testing::LoadOneDayGrid();
    ASSERT_TRUE(grid.has_value()) << grid.error();
    mag_ = tiegcm::MagneticGrid::FromGrid(*grid);
  }

  tiegcm::MagneticGrid mag_;
};

TEST_F(MagneticGridTest, DimensionsAndPoleEnds) {
  EXPECT_EQ(mag_.nmlat, 97);
  EXPECT_EQ(mag_.nmlon, 80);
  EXPECT_NEAR(mag_.ylatm[0], -kPi / 2.0, kAngleTolerance);
  EXPECT_NEAR(mag_.ylatm[mag_.nmlat - 1], kPi / 2.0, kAngleTolerance);
}

TEST_F(MagneticGridTest, YlatmMonotonicAndAntisymmetric) {
  for (int j = 0; j + 1 < mag_.nmlat; ++j) {
    ASSERT_LT(mag_.ylatm[j], mag_.ylatm[j + 1]) << "ylatm 非单调，j=" << j;
  }
  double antisym = 0.0;
  for (int j = 0; j < mag_.nmlat; ++j) {
    antisym = std::max(antisym,
                       std::fabs(mag_.ylatm[mag_.nmlat - 1 - j] + mag_.ylatm[j]));
  }
  EXPECT_LT(antisym, kAngleTolerance) << "ylatm 南北反对称差过大";
}

TEST_F(MagneticGridTest, YlatmAtTheta0MatchesClosedForm) {
  // theta0=45 deg falls at 0-based idx 72; mapped ylatm=29.916486 deg.
  EXPECT_NEAR(mag_.ylatm[72] * kRtd, 29.916486, 1.0e-4);
}

TEST_F(MagneticGridTest, YlonmUniformFromMinusPiToPlusPi) {
  const double dlonm = 2.0 * kPi / mag_.nmlon;
  EXPECT_NEAR(mag_.ylonm[0], -kPi, kAngleTolerance);
  EXPECT_NEAR(mag_.ylonm[mag_.nmlon], kPi, 1.0e-9);
  for (int i = 0; i <= mag_.nmlon; ++i) {
    EXPECT_NEAR(mag_.ylonm[i], -kPi + i * dlonm, kAngleTolerance)
        << "ylonm 非均匀，i=" << i;
  }
}

TEST_F(MagneticGridTest, Rcos0sIsSymmetricAndSubunitary) {
  EXPECT_NEAR(mag_.rcos0s[0], 1.0, kAngleTolerance);
  EXPECT_NEAR(mag_.rcos0s[mag_.nmlat - 1], 1.0, kAngleTolerance);
  EXPECT_NEAR(mag_.rcos0s[48], 1.0, kAngleTolerance);

  double rc_min = std::numeric_limits<double>::infinity();
  double rc_sym = 0.0;
  for (int j = 0; j < mag_.nmlat; ++j) {
    ASSERT_GE(mag_.rcos0s[j], 0.0);
    ASSERT_LE(mag_.rcos0s[j], 1.0 + kAngleTolerance) << "rcos0s 越界，j=" << j;
    rc_min = std::min(rc_min, mag_.rcos0s[j]);
    rc_sym = std::max(rc_sym,
                      std::fabs(mag_.rcos0s[mag_.nmlat - 1 - j] - mag_.rcos0s[j]));
  }
  EXPECT_GT(rc_min, 0.7) << "rcos0s 最小值应约 0.813";
  EXPECT_LT(rc_min, 0.95);
  EXPECT_LT(rc_sym, kAngleTolerance) << "rcos0s 南北不对称";
}

// sunloc: 2002 day 81 (near vernal equinox) 0 UT; subsolar lat should be near 0, lon near +-180.
TEST(ApexSunloc, NearEquinoxSubsolarAndDipoleLongitude) {
  tiegcm::ApexFortranBackend apex;
  const tiegcm::SunLocation sun = apex.Sunloc(2002, 81, 0.0);

  ASSERT_TRUE(std::isfinite(sun.subsol_lat_deg));
  EXPECT_LE(std::fabs(sun.subsol_lat_deg), 2.5) << "春分日下点纬度应近 0";
  ASSERT_TRUE(std::isfinite(sun.subsol_lon_deg));
  EXPECT_GE(std::fabs(sun.subsol_lon_deg), 170.0)
      << "0 UT 日下点经度应近 ±180";

  ASSERT_TRUE(std::isfinite(sun.dipole_lon_deg));
  EXPECT_GE(sun.dipole_lon_deg, -180.0);
  EXPECT_LE(sun.dipole_lon_deg, 180.0);
  // The dipole frame is rotated ~72 deg relative to geographic, so the two must
  // differ significantly; otherwise dypol's rtd is uninitialized (colat=elon=0
  // makes solgmlon return the geographic longitude unchanged).
  EXPECT_GE(std::fabs(sun.dipole_lon_deg - sun.subsol_lon_deg), 10.0)
      << "太阳偶极经度未相对地理经度旋转，dypol 可能未初始化";
  // Expected value computed independently via the solgmlon formula (colat~10.37 deg, elon~-71.67 deg).
  EXPECT_NEAR(sun.dipole_lon_deg, -106.4, 0.5);
}

// Run Heelis on the real magnetic grid and real solar longitude to verify physical potential magnitude.
TEST(HeelisOnRealGrid, PotentialHasKilovoltRange) {
  auto grid = tiegcm::testing::LoadOneDayGrid();
  ASSERT_TRUE(grid.has_value()) << grid.error();
  const tiegcm::MagneticGrid m = tiegcm::MagneticGrid::FromGrid(*grid);

  tiegcm::ApexFortranBackend apex;
  const tiegcm::SunLocation sun = apex.Sunloc(2002, 81, 0.0);
  const double sunlon = sun.dipole_lon_deg / kRtd;
  const tiegcm::HeelisParams p =
      tiegcm::AuroraConsHeelis(30.0, 0.0, /*heelis=*/true);
  const std::size_t nmlonp1 = static_cast<std::size_t>(m.nmlon + 1);
  std::vector<double> phihm(nmlonp1 * static_cast<std::size_t>(m.nmlat), 0.0);
  tiegcm::HeelisPotential(p, m.ylatm, m.ylonm, sunlon, phihm);

  double vmin = std::numeric_limits<double>::infinity();
  double vmax = -std::numeric_limits<double>::infinity();
  for (const double v : phihm) {
    ASSERT_TRUE(std::isfinite(v)) << "真实磁网格上 phihm 出现非有限值";
    vmin = std::min(vmin, v);
    vmax = std::max(vmax, v);
  }
  EXPECT_GT(vmax - vmin, 5000.0);
  EXPECT_LT(vmax - vmin, 1.0e5) << "峰谷差 " << vmax - vmin << " V 不在 kV 量级";
}

}  // namespace
