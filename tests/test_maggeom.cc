// Full apxparm assembly (SetupMagneticGeometry) + consdyn dt0dts/dt1dts.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "apex.h"
#include "grid.h"
#include "mag_geometry.h"
#include "mag_grid.h"
#include "test_data.h"

namespace {

using tiegcm::testing::kPi;
using tiegcm::testing::kRtd;

constexpr double kFieldTolerance = 1e-12;
constexpr double kRoundTripTolerance = 0.2;  // deg
constexpr double kInterpTolerance = 1e-10;   // rad

// Assemble dynamo=1 and dynamo=0 magnetic geometries once for sharing across tests (full apxparm assembly
// is expensive, and ApexFortranBackend setup state is process-shared, so mall round-trips reuse the same instance).
struct GeometryContext {
  tiegcm::ApexFortranBackend apex;
  tiegcm::MagneticGrid mag;
  tiegcm::MagneticGeometry dyn;
  tiegcm::MagneticGeometry nodyn;
};

GeometryContext& Ctx() {
  static GeometryContext ctx = [] {
    const tiegcm::Grid grid = *tiegcm::testing::LoadOneDayGrid();
    GeometryContext c;
    c.mag = tiegcm::MagneticGrid::FromGrid(grid);
    const double date = 2002.0 + 81.0 / 366.0;
    c.dyn = *tiegcm::SetupMagneticGeometry(date, grid, c.mag, c.apex,
                                           /*dynamo=*/1);
    c.nodyn = *tiegcm::SetupMagneticGeometry(date, grid, c.mag, c.apex,
                                             /*dynamo=*/0);
    return c;
  }();
  return ctx;
}

}  // namespace

TEST(MagneticGeometry, GridDimensionsAndFieldRanges) {
  const tiegcm::MagneticGeometry& g = Ctx().dyn;
  EXPECT_EQ(g.nlat, 72);
  EXPECT_EQ(g.nlon, 144);
  EXPECT_EQ(g.nmlat, 97);
  EXPECT_EQ(g.nmlon, 80);

  double bmin = std::numeric_limits<double>::infinity();
  double bmax = -std::numeric_limits<double>::infinity();
  double amin = std::numeric_limits<double>::infinity();
  double amax = -std::numeric_limits<double>::infinity();
  int non_positive = 0;
  int non_finite = 0;
  int index_out_of_range = 0;
  int weight_out_of_range = 0;
  for (int j = 0; j <= g.nlatp1; ++j) {
    for (int i = 1; i <= g.nlonp1; ++i) {
      const std::size_t x = g.Geo(i, j);
      const double bmod = g.bmod[x];
      if (!std::isfinite(bmod) || !(bmod > 0.0)) ++non_positive;
      bmin = std::min(bmin, bmod);
      bmax = std::max(bmax, bmod);
      const double alatm = g.alatm[x];
      if (!std::isfinite(alatm)) ++non_finite;
      amin = std::min(amin, alatm);
      amax = std::max(amax, alatm);
      if (!std::isfinite(g.p[x]) || !(g.p[x] > 0.0)) ++non_positive;
      if (!std::isfinite(g.rjacd[x])) ++non_finite;
      if (!(g.im[x] >= 1 && g.im[x] <= g.nmlon)) ++index_out_of_range;
      if (!(g.jm[x] >= 1 && g.jm[x] <= g.nmlat - 1)) ++index_out_of_range;
      if (!(g.dim[x] >= 0.0 && g.dim[x] < 1.0 + kFieldTolerance)) {
        ++weight_out_of_range;
      }
      if (!(g.djm[x] >= 0.0 && g.djm[x] <= 1.0 + kFieldTolerance)) {
        ++weight_out_of_range;
      }
      for (int k = 1; k <= 3; ++k) {
        for (int m = 1; m <= 2; ++m) {
          if (!std::isfinite(g.av[g.AvIdx(i, j, k, m)])) ++non_finite;
        }
      }
    }
  }
  EXPECT_EQ(non_positive, 0) << "bmod/p 存在非正或非有限的点";
  EXPECT_EQ(non_finite, 0) << "alatm/rjacd/av 存在非有限的点";
  EXPECT_EQ(index_out_of_range, 0) << "im/jm 越界";
  EXPECT_EQ(weight_out_of_range, 0) << "dim/djm 越界";

  // At 130 km, |B| is ~0.15..0.75 Gauss.
  EXPECT_GT(bmin, 0.15);
  EXPECT_LT(bmax, 0.75);
  EXPECT_GE(amin, -kPi / 2 - 1e-9) << "alatm 超出 ±π/2";
  EXPECT_LE(amax, kPi / 2 + 1e-9) << "alatm 超出 ±π/2";
}

TEST(MagneticGeometry, InteriorQuantitiesArePositiveAndNormalized) {
  const tiegcm::MagneticGeometry& g = Ctx().dyn;
  double be_min = std::numeric_limits<double>::infinity();
  double be_max = -std::numeric_limits<double>::infinity();
  int non_positive = 0;
  int not_normalized = 0;
  for (int j = 1; j <= g.nlat; ++j) {
    for (int i = 1; i <= g.nlonp1; ++i) {
      const std::size_t k = g.Interior(i, j);
      if (!std::isfinite(g.dddarr[k]) || !(g.dddarr[k] > 0.0)) ++non_positive;
      if (!std::isfinite(g.be3arr[k]) || !(g.be3arr[k] > 0.0)) ++non_positive;
      be_min = std::min(be_min, g.be3arr[k]);
      be_max = std::max(be_max, g.be3arr[k]);
      if (std::fabs(g.cslatm[k] * g.cslatm[k] + g.snlatm[k] * g.snlatm[k] - 1.0) >
          kFieldTolerance) {
        ++not_normalized;
      }
    }
  }
  EXPECT_EQ(non_positive, 0) << "dddarr/be3arr 存在非正或非有限的点";
  EXPECT_EQ(not_normalized, 0) << "cslatm^2+snlatm^2 != 1";
  EXPECT_GT(be_max, be_min);

  for (int j = 0; j <= g.nlatp1; ++j) {
    EXPECT_NEAR(g.cslatg[j] * g.cslatg[j] + g.snlatg[j] * g.snlatg[j], 1.0,
                kFieldTolerance)
        << "cslatg^2+snlatg^2 != 1 @j=" << j;
  }
}

// Mag->Geo interpolation: wt partition of unity, ig/jg bounds.
TEST(MagneticGeometry, MagSideWeightsPartitionUnity) {
  const tiegcm::MagneticGeometry& g = Ctx().dyn;
  int weight_out_of_range = 0;
  int not_partition = 0;
  int index_out_of_range = 0;
  for (int j = 1; j <= g.nmlat; ++j) {
    for (int i = 1; i <= g.nmlonp1; ++i) {
      const std::size_t x = g.Mag(i, j);
      double sum = 0.0;
      for (int w = 1; w <= 4; ++w) {
        const double v = g.wt[g.WtIdx(w, i, j)];
        if (!(v >= -kFieldTolerance && v <= 1.0 + kFieldTolerance)) {
          ++weight_out_of_range;
        }
        sum += v;
      }
      if (std::fabs(sum - 1.0) > kFieldTolerance) ++not_partition;
      if (!(g.ig[x] >= 1 && g.ig[x] <= g.nlon)) ++index_out_of_range;
      if (!(g.jg[x] >= 1 && g.jg[x] <= g.nlatp1)) ++index_out_of_range;
    }
  }
  EXPECT_EQ(weight_out_of_range, 0) << "wt 越界 [0,1]";
  EXPECT_EQ(not_partition, 0) << "wt 非单位分解";
  EXPECT_EQ(index_out_of_range, 0) << "ig/jg 越界";
}

// Round-trip of gdlatdeg/gdlondeg via apex_mall should return to (ylatm,ylonm). On magnetic pole rows
// (j=1,nmlat) quasi-dipole longitude is singular: all longitudes converge to the same point and alon
// returned by apex_mall is meaningless, so skip the longitude round-trip (consistent with heelis).
TEST(MagneticGeometry, MagToGeoRoundTripViaApexMall) {
  auto& ctx = Ctx();
  const tiegcm::MagneticGeometry& g = ctx.dyn;
  const tiegcm::MagneticGrid& m = ctx.mag;
  double rt_lat = 0.0;
  double rt_lon = 0.0;
  int mall_failures = 0;
  for (int j = 1; j <= g.nmlat; ++j) {
    for (int i = 1; i <= g.nmlonp1; ++i) {
      if (j == 1 || j == g.nmlat) continue;
      const std::size_t x = g.Mag(i, j);
      int ier = 0;
      const tiegcm::ApexPoint p =
          ctx.apex.Mall(g.gdlatdeg[x], g.gdlondeg[x], 130.0, 130.0, &ier);
      if (ier != 0) {
        ++mall_failures;
        continue;
      }
      rt_lat = std::max(rt_lat, std::fabs(p.xlatqd - m.ylatm[j - 1] * kRtd));
      const double want = m.ylonm[i - 1] * kRtd;
      const double dlon = std::fmod(p.alon - want + 540.0, 360.0) - 180.0;
      rt_lon = std::max(rt_lon, std::fabs(dlon));
    }
  }
  EXPECT_EQ(mall_failures, 0) << "往返 apex_mall 有失败点";
  EXPECT_LT(rt_lat, kRoundTripTolerance) << "磁->地理往返纬度误差过大";
  EXPECT_LT(rt_lon, kRoundTripTolerance) << "磁->地理往返经度误差过大";
}

// Geo->Mag interpolation base-point bilinear identity: alonm and alatm must be accurately reconstructed by (im,jm,dim,djm).
TEST(MagneticGeometry, GeoToMagneticBilinearInterpolationIdentity) {
  auto& ctx = Ctx();
  const tiegcm::MagneticGeometry& g = ctx.dyn;
  const tiegcm::MagneticGrid& m = ctx.mag;
  double lat_err = 0.0;
  double lon_err = 0.0;
  for (int j = 0; j <= g.nlatp1; ++j) {
    for (int i = 1; i <= g.nlonp1; ++i) {
      const std::size_t x = g.Geo(i, j);
      const int im = g.im[x];
      const int jm = g.jm[x];
      const double lon_i =
          (1.0 - g.dim[x]) * m.ylonm[im - 1] + g.dim[x] * m.ylonm[im];
      const double lat_i =
          (1.0 - g.djm[x]) * m.ylatm[jm - 1] + g.djm[x] * m.ylatm[jm];
      lat_err = std::max(lat_err, std::fabs(lat_i - g.alatm[x]));
      lon_err = std::max(lon_err, std::fabs(lon_i - g.alonm[x]));
    }
  }
  EXPECT_LT(lat_err, kInterpTolerance) << "alatm 双线性重构误差过大";
  EXPECT_LT(lon_err, kInterpTolerance) << "alonm 双线性重构误差过大";
}

// consdyn: at poles dt0dts=1, dt1dts=0; at equator dt0dts=0; non-equator interior points have positive dt0dts.
TEST(MagneticGeometry, ConsdynPoleEquatorBehaviour) {
  for (const auto* g : {&Ctx().dyn, &Ctx().nodyn}) {
    const int eq = (g->nmlat - 1) / 2;  // 0-based equator index
    EXPECT_NEAR(g->dt0dts[0], 1.0, kFieldTolerance) << "南极 dt0dts 应为 1";
    EXPECT_NEAR(g->dt0dts[g->nmlat - 1], 1.0, kFieldTolerance)
        << "北极 dt0dts 应为 1";
    EXPECT_NEAR(g->dt1dts[0], 0.0, kFieldTolerance) << "极点 dt1dts 应为 0";
    EXPECT_NEAR(g->dt1dts[g->nmlat - 1], 0.0, kFieldTolerance)
        << "极点 dt1dts 应为 0";
    EXPECT_NEAR(g->dt0dts[eq], 0.0, kFieldTolerance) << "赤道 dt0dts 应为 0";
    for (int j = 1; j <= g->nmlat - 2; ++j) {
      ASSERT_TRUE(std::isfinite(g->dt0dts[j])) << "dt0dts 非有限，j=" << j;
      if (j != eq) {
        // At the equator tanths=0 -> dt0dts=0; all other interior points must be positive.
        EXPECT_GT(g->dt0dts[j], 0.0) << "非赤道 dt0dts 应为正，j=" << j;
      }
    }
  }
}

// When dynamo<=0, dt1dts is identically 0; when dynamo>0, interior points are nonzero and equator is ~r0/r1≈60.9.
// dt0dts is analytically identical in both modes (sqrt(1+4tanths^2) cancels), only dt1dts differs.
TEST(MagneticGeometry, ConsdynSwitchesWithDynamoFlag) {
  auto& ctx = Ctx();
  const int eq = (ctx.dyn.nmlat - 1) / 2;
  double dyn_max = 0.0;
  double nodyn_max = 0.0;
  double dt0_diff = 0.0;
  for (int j = 1; j <= ctx.dyn.nmlat - 2; ++j) {
    dyn_max = std::max(dyn_max, std::fabs(ctx.dyn.dt1dts[j]));
    nodyn_max = std::max(nodyn_max, std::fabs(ctx.nodyn.dt1dts[j]));
    dt0_diff = std::max(dt0_diff,
                        std::fabs(ctx.dyn.dt0dts[j] - ctx.nodyn.dt0dts[j]));
  }
  EXPECT_DOUBLE_EQ(nodyn_max, 0.0) << "无发电机时 dt1dts 应恒为 0";
  EXPECT_GT(dyn_max, 0.0) << "有发电机时 dt1dts 内点应非零";
  EXPECT_GE(std::fabs(ctx.dyn.dt1dts[eq]), 1.0) << "有发电机时赤道 dt1dts 应显著非零";
  EXPECT_LT(dt0_diff, kFieldTolerance) << "dt0dts 应与 dynamo 标志无关";
}
