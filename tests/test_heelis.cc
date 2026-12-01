// HEELIS potential kernel: closed-form parameters, By asymmetry and clamping, symmetry, and two-cell structure.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "heelis.h"
#include "test_data.h"

namespace {

using tiegcm::testing::kDtr;
using tiegcm::testing::kPi;

// Synthetic magnetic grid: longitude matches ylonm from cons.F (uniform -pi..pi),
// latitude uses a uniform stand-in. Real ylatm is non-uniform in magnetic latitude
// (equidistant in auxiliary angle then mapped), which belongs to apex/consdyn integration;
// flwv32 is independent of grid generation and only needs a N-S symmetric grid here.
struct MagGrid {
  int nmlat = 0;
  int nmlon = 0;
  std::vector<double> ylatm;  // nmlat
  std::vector<double> ylonm;  // nmlon+1

  int nmlonp1() const { return nmlon + 1; }
  std::size_t size() const {
    return static_cast<std::size_t>(nmlonp1()) *
           static_cast<std::size_t>(nmlat);
  }
};

MagGrid MakeGrid(int nres) {
  MagGrid g;
  g.nmlat = 3 * (1 << nres) + 1;  // nres=5 -> 97
  g.nmlon = 5 * (1 << (nres - 1));  // nres=5 -> 80
  const int nmlonp1 = g.nmlon + 1;
  const double dlonm = 2.0 * kPi / g.nmlon;
  g.ylonm.resize(nmlonp1);
  for (int i = 0; i < nmlonp1; ++i) {
    g.ylonm[i] = -kPi + i * dlonm;
  }
  const double dlatm = kPi / (g.nmlat - 1);
  g.ylatm.resize(g.nmlat);
  for (int j = 0; j < g.nmlat; ++j) {
    g.ylatm[j] = -kPi / 2.0 + j * dlatm;
  }
  return g;
}

}  // namespace

// Closed-form heelis parameters in aurora_cons for the one-day run: ctpoten=30, by=0.
TEST(HeelisParams, ClosedFormValuesAtByZero) {
  const tiegcm::HeelisParams p =
      tiegcm::AuroraConsHeelis(30.0, 0.0, /*heelis=*/true);
  // theta0 = (-3.80 + 8.48*30^0.1875) deg = 0.213726120 rad
  EXPECT_NEAR(p.theta0[0], 0.213726120, 1.0e-8);
  EXPECT_NEAR(p.theta0[1], p.theta0[0], 1.0e-15);
  EXPECT_NEAR(p.psim[0], 13200.0, 1.0e-9);
  EXPECT_NEAR(p.psie[0], -16800.0, 1.0e-9)
      << "psim/psie 应为 0.44/-0.56 * ctpoten * 1000";
  EXPECT_NEAR(p.pcen[0], -5040.0, 1.0e-9);
  EXPECT_NEAR(p.pcen[1], -5040.0, 1.0e-9)
      << "by=0 时 pcen 两半球应相等，为 -0.168*30000";
  EXPECT_NEAR(p.offc[0], 1.1 * kDtr, 1.0e-12);
  EXPECT_NEAR(p.dskofc[0], -0.08 * kDtr, 1.0e-12);
  EXPECT_NEAR(p.rr1[0], -2.6, 1.0e-15);

  // At by=0, parameters for both hemispheres should match term-by-term.
  EXPECT_NEAR(p.dskofc[1], p.dskofc[0], 1.0e-15);
  EXPECT_NEAR(p.phid[1], p.phid[0], 1.0e-15);
  EXPECT_NEAR(p.phin[1], p.phin[0], 1.0e-15) << "by=0 时南北半球参数应对称";
}

TEST(HeelisParams, ByAsymmetryAndHeelisClamp) {
  const tiegcm::HeelisParams p5 =
      tiegcm::AuroraConsHeelis(30.0, 5.0, /*heelis=*/true);
  EXPECT_NEAR(p5.dskofc[0], (-0.08 + 0.75) * kDtr, 1.0e-12);
  EXPECT_NEAR(p5.dskofc[1], (-0.08 - 0.75) * kDtr, 1.0e-12)
      << "by=5 时 dskofc 南北应反号偏移";
  EXPECT_NEAR(p5.pcen[0], (-0.168 + 0.135) * 30000.0, 1.0e-9);
  EXPECT_NEAR(p5.pcen[1], (-0.168 - 0.135) * 30000.0, 1.0e-9)
      << "by=5 时 pcen 南北应不同";

  // by=10 exceeds upper bound 7: HEELIS clamps it, non-HEELIS does not.
  const tiegcm::HeelisParams clamped =
      tiegcm::AuroraConsHeelis(30.0, 10.0, /*heelis=*/true);
  const tiegcm::HeelisParams raw =
      tiegcm::AuroraConsHeelis(30.0, 10.0, /*heelis=*/false);
  EXPECT_NEAR(clamped.dskofc[0], (-0.08 + 0.15 * 7.0) * kDtr, 1.0e-12)
      << "HEELIS 应把 by 限幅到 7";
  EXPECT_NEAR(raw.dskofc[0], (-0.08 + 0.15 * 10.0) * kDtr, 1.0e-12)
      << "非 HEELIS 不应限幅 by";

  // by=-12 is below lower bound -11.
  const tiegcm::HeelisParams low =
      tiegcm::AuroraConsHeelis(30.0, -12.0, /*heelis=*/true);
  EXPECT_NEAR(low.dskofc[0], (-0.08 + 0.15 * (-11.0)) * kDtr, 1.0e-12)
      << "HEELIS 应把 by 限幅到 -11";
}

class HeelisPotentialTest : public ::testing::Test {
 protected:
  void SetUp() override {
    grid_ = MakeGrid(5);
    params_ = tiegcm::AuroraConsHeelis(30.0, 0.0, /*heelis=*/true);
    phihm_.assign(grid_.size(), 0.0);
    tiegcm::HeelisPotential(params_, grid_.ylatm, grid_.ylonm, /*sunlon=*/0.0,
                            phihm_);
  }

  std::size_t Index(int j, int i) const {
    return static_cast<std::size_t>(j) * grid_.nmlonp1() + i;
  }

  MagGrid grid_;
  tiegcm::HeelisParams params_;
  std::vector<double> phihm_;
};

TEST_F(HeelisPotentialTest, ValuesAreFiniteWithKilovoltRange) {
  double vmin = std::numeric_limits<double>::infinity();
  double vmax = -std::numeric_limits<double>::infinity();
  for (const double v : phihm_) {
    ASSERT_TRUE(std::isfinite(v)) << "phihm 出现非有限值";
    vmin = std::min(vmin, v);
    vmax = std::max(vmax, v);
  }
  // For ctpoten=30 kV, peak-to-trough difference should be on the kV scale.
  EXPECT_GT(vmax - vmin, 5000.0);
  EXPECT_LT(vmax - vmin, 1.0e5) << "phihm 峰谷差 " << vmax - vmin << " V";
}

TEST_F(HeelisPotentialTest, LowLatitudeAndEquatorialRingAreZero) {
  for (int j = 0; j < grid_.nmlat; ++j) {
    if (std::fabs(grid_.ylatm[j]) <= kPi / 6.0) {
      for (int i = 0; i < grid_.nmlonp1(); ++i) {
        EXPECT_EQ(phihm_[Index(j, i)], 0.0)
            << "低纬 |mlat|<=30deg 处 phihm 应为 0，j=" << j;
      }
    }
  }
}

TEST_F(HeelisPotentialTest, PeriodicLongitudeColumnRepeats) {
  for (int j = 0; j < grid_.nmlat; ++j) {
    EXPECT_EQ(phihm_[Index(j, grid_.nmlon)], phihm_[Index(j, 0)])
        << "周期点 phihm(nmlonp1) 应等于 phihm(1)，j=" << j;
  }
}

// At by=0, N/S hemispheres are symmetric at equal |mlat|: row j matches row nmlat-1-j.
// Skip two singular row types:
//  1) Both magnetic poles: coslat=0, auroral longitude atan2(~0, .) is undefined, and
//     +/-1e-16 sign noise flips phase by 2*pi; Fortran has the same singularity.
//  2) Rows landing exactly on the |mlat|=pi/6 cutoff: a uniform synthetic grid hits 30 deg
//     exactly, whereas -pi/6 and +pi/6 are not exact floating-point negatives of each other,
//     so `> pi/6` triggers on one side and not the other. Real magnetic grids are non-uniform
//     and never hit this knife-edge.
TEST_F(HeelisPotentialTest, NorthSouthSymmetricAtByZero) {
  double sym_diff = 0.0;
  int sym_j = -1;
  for (int j = 1; j < grid_.nmlat - 1; ++j) {
    if (std::fabs(std::fabs(grid_.ylatm[j]) - kPi / 6.0) < 1.0e-9) continue;
    const int jm = grid_.nmlat - 1 - j;
    for (int i = 0; i < grid_.nmlonp1(); ++i) {
      const double d = std::fabs(phihm_[Index(j, i)] - phihm_[Index(jm, i)]);
      if (d > sym_diff) {
        sym_diff = d;
        sym_j = j;
      }
    }
  }
  EXPECT_LT(sym_diff, 1.0e-9) << "by=0 时南北半球应对称，最大差在 j=" << sym_j;
}

TEST_F(HeelisPotentialTest, SunLongitudeShiftByTwoPiIsInvisible) {
  std::vector<double> shifted(grid_.size(), 0.0);
  tiegcm::HeelisPotential(params_, grid_.ylatm, grid_.ylonm,
                          /*sunlon=*/2.0 * kPi, shifted);
  double sun_diff = 0.0;
  for (std::size_t idx = 0; idx < grid_.size(); ++idx) {
    sun_diff = std::max(sun_diff, std::fabs(phihm_[idx] - shifted[idx]));
  }
  EXPECT_LT(sun_diff, 1.0e-9) << "sunlon 平移 2π 应不改变 phihm";
}

TEST_F(HeelisPotentialTest, HighLatitudeRowVariesWithLongitude) {
  const int jrow = 90;  // ylatm ~= 78.7 deg N, near the polar cap / convection reversal boundary
  double rmin = std::numeric_limits<double>::infinity();
  double rmax = -std::numeric_limits<double>::infinity();
  for (int i = 0; i < grid_.nmlon; ++i) {
    rmin = std::min(rmin, phihm_[Index(jrow, i)]);
    rmax = std::max(rmax, phihm_[Index(jrow, i)]);
  }
  EXPECT_GT(rmax - rmin, 100.0) << "高纬行 j=90 电位随经度变化过小（双胞缺失）";
}
