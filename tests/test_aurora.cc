// Non-AMIE branch of aurora.F. Expected values are independently computed
// literals rather than re-derived from the function under test.
#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <vector>

#include "aurora.h"
#include "constants.h"
#include "grid.h"
#include "heelis.h"
#include "state.h"
#include "workspace.h"

namespace {

using tiegcm::Aion;
using tiegcm::ApplyAurora;
using tiegcm::AuroraConsHeelis;
using tiegcm::AuroraConsOval;
using tiegcm::AuroraForcing;
using tiegcm::AuroraOval;
using tiegcm::DerivedConstants;
using tiegcm::Grid;
using tiegcm::GridSpec;
using tiegcm::OplusMagnetic;
using tiegcm::State;
using tiegcm::ThermalWorkspace;

constexpr double kPi = 3.14159265358979323846;

Grid CoarseGrid() {
  GridSpec spec;
  spec.dlat_deg = 5;
  spec.dlon_deg = 5;
  spec.dlev = 0.5;
  spec.zibot = -7;
  spec.zitop = 7;
  spec.nres_grid = 5;
  auto grid = Grid::FromSpec(spec);
  if (!grid) {
    throw std::runtime_error(grid.error());
  }
  return *grid;
}

TEST(AuroraCons, Power18Ctpoten30By0MatchesTheLiterals) {
  const AuroraOval p = AuroraConsOval(18.0, 30.0, 0.0, true);
  EXPECT_DOUBLE_EQ(p.e0, 2.2876718619409249e+00);
  EXPECT_DOUBLE_EQ(p.ree, 3.0263437234030782e-01);
  EXPECT_DOUBLE_EQ(p.h0, 5.1094513852134003e-02);
  EXPECT_DOUBLE_EQ(p.rh, 1.9726729291204095e-01);
  // 8 frames from reference file sech_3h_noE.nc: e1/e2/h1/h2/alfac/ec/alfad/ed.
  EXPECT_DOUBLE_EQ(p.e1, 1.5953437238818501e+00);
  EXPECT_DOUBLE_EQ(p.e2, 2.98);
  EXPECT_DOUBLE_EQ(p.h1, 2.35);
  EXPECT_DOUBLE_EQ(p.h2, 3.505);
  EXPECT_DOUBLE_EQ(p.alfac, 0.1);
  EXPECT_DOUBLE_EQ(p.ec, 0.07212);
  EXPECT_DOUBLE_EQ(p.alfad, 0.5);
  EXPECT_DOUBLE_EQ(p.ed, 0.012);
  const std::array<double, 2> crit =
      AuroraCriticalDegrees(p, /*gamera=*/false, 0.0, 0.0);
  EXPECT_DOUBLE_EQ(crit[0], 1.7245604656044943e+01);
  EXPECT_DOUBLE_EQ(crit[1], 3.2245604656044940e+01);
  EXPECT_DOUBLE_EQ(p.theta0[0], 2.1372612014553199e-01);
  EXPECT_DOUBLE_EQ(p.theta0[1], p.theta0[0]);
  EXPECT_DOUBLE_EQ(p.rrad[0], 3.4905261897128820e-01);
  EXPECT_DOUBLE_EQ(p.alfa0, 1.75);
  EXPECT_DOUBLE_EQ(p.ralfa, 1.4285714285714285e-01);
  EXPECT_DOUBLE_EQ(p.rroth, 1.1716763050347351e-01);
  EXPECT_DOUBLE_EQ(p.rrote, -1.8754019816702966e-02);
  EXPECT_DOUBLE_EQ(p.fc, 2.2509373199999994e+08);
  EXPECT_DOUBLE_EQ(p.fd, 7.4906399999999991e+06);
  EXPECT_DOUBLE_EQ(p.phid[0], -6.8329640215577991e-01);
  EXPECT_DOUBLE_EQ(p.phid[1], p.phid[0]);
  EXPECT_DOUBLE_EQ(p.offa[0], kPi / 180.0);
  EXPECT_DOUBLE_EQ(p.dskofa[0], 0.0);
  EXPECT_DOUBLE_EQ(p.e20, 1.0e-80);
}

TEST(AuroraCons, Theta0AndPhidMatchHeelis) {
  const auto heelis = AuroraConsHeelis(30.0, 12.0, true);
  const AuroraOval oval = AuroraConsOval(18.0, 30.0, 12.0, true);
  EXPECT_DOUBLE_EQ(oval.theta0[0], heelis.theta0[0]);
  EXPECT_DOUBLE_EQ(oval.theta0[1], heelis.theta0[1]);
  EXPECT_DOUBLE_EQ(oval.phid[0], heelis.phid[0]);
  EXPECT_DOUBLE_EQ(oval.phid[1], heelis.phid[1]);

  // by=20 is clamped to 7 by HEELIS; both sides must clamp identically.
  const auto clamped = AuroraConsHeelis(30.0, 20.0, true);
  const AuroraOval limited = AuroraConsOval(18.0, 30.0, 20.0, true);
  EXPECT_DOUBLE_EQ(limited.phid[0], clamped.phid[0]);
  EXPECT_DOUBLE_EQ(limited.phid[1], clamped.phid[1]);
  EXPECT_NE(limited.phid[0], limited.phid[1]);
}

TEST(Aion, UnitColumnMatchesTheRobleCoefficients) {
  const double si1[] = {1.0};
  double so1[] = {0.0};
  Aion(si1, so1);
  EXPECT_DOUBLE_EQ(so1[0], 5.0770132990412664e-01);

  const double si2[] = {2.5};
  double so2[] = {0.0};
  Aion(si2, so2);
  EXPECT_DOUBLE_EQ(so2[0], 5.0015493842112091e-01);
}

// On the 5 deg grid, j=1 is geographic lat -87.5 deg (ionization active) and
// j=18 is -2.5 deg (inactive). Both are placed at magnetic lat 71 deg, mag lon
// 0, and solar lon 0, giving the same qteaur literal.
TEST(ApplyAurora, IonsStartAtThirtyDegreesAndQteaurIsEverywhere) {
  const Grid grid = CoarseGrid();
  ASSERT_NEAR(grid.Glat(1), -87.5, 1e-12);
  ASSERT_NEAR(grid.Glat(18), -2.5, 1e-12);

  State state(grid);
  ThermalWorkspace work(grid, 1, grid.Nlonp4(), 1, grid.Nlat());
  const DerivedConstants constants(grid, 30, 0);
  OplusMagnetic magnetic(grid);
  const double rlatm = 71.0 * kPi / 180.0;
  magnetic.rlatm(3, 1) = rlatm;
  magnetic.rlonm(3, 1) = 0.0;
  magnetic.rlatm(3, 18) = rlatm;
  magnetic.rlonm(3, 18) = 0.0;

  const int level = state.itp;
  for (int k = 1; k <= grid.Nlevp1(); ++k) {
    state.o2(k, 3, 1, level) = 0.2;
    state.o1(k, 3, 1, level) = 0.6;
    state.he(k, 3, 1, level) = 1.0e-6;
    state.n2(k, 3, 1) = 0.2;
    state.xnmbar(k, 3, 1, level) = 1.0e12;
    state.scht(k, 3, 1, level) = 5.0e6;
  }

  AuroraForcing forcing;
  forcing.power = 18.0;
  forcing.ctpoten = 30.0;
  forcing.by_imf = 0.0;
  forcing.heelis = true;
  forcing.sunlon_rad = 0.0;

  constexpr double kPoison = 3.0;
  work.qo2p.Fill(kPoison);
  work.qop.Fill(kPoison);
  work.qn2p.Fill(kPoison);
  work.qnp.Fill(kPoison);
  work.qtef.Fill(kPoison);

  ApplyAurora(constants, grid, state, level, magnetic, forcing, 1,
              grid.Nlevp1(), 3, 3, 18, 18, &work);
  EXPECT_DOUBLE_EQ(work.qteaur(3, 18), -6.9999992739630616e+08);
  // Below 30 deg, ionization is skipped while all five flux surfaces are still
  // written. NFLUX = EFLUX / (fac_p2e * ALFA).
  EXPECT_GT(work.alfa(3, 18), 0.0);
  EXPECT_GT(work.eflux(3, 18), 0.0);
  EXPECT_DOUBLE_EQ(work.nflux(3, 18),
                   work.eflux(3, 18) / (3.204e-9 * work.alfa(3, 18)));
  const double ec = (0.24 + 0.0067 * 18.0) / 5.0;
  const double ed = 0.0012 + 0.0006 * 18.0;
  EXPECT_GT(work.cusp(3, 18), 0.0);
  EXPECT_LE(work.cusp(3, 18), 2.0 * ec);
  EXPECT_GT(work.drizzle(3, 18), 0.0);
  EXPECT_LE(work.drizzle(3, 18), ed);
  EXPECT_DOUBLE_EQ(work.qo2p(4, 3, 18), kPoison);
  EXPECT_DOUBLE_EQ(work.qnp(4, 3, 18), kPoison);
  EXPECT_DOUBLE_EQ(work.qtef(4, 3, 18), kPoison);

  work.qo2p.Fill(0.0);
  work.qop.Fill(0.0);
  work.qn2p.Fill(0.0);
  work.qnp.Fill(0.0);
  work.qtef.Fill(0.0);
  ApplyAurora(constants, grid, state, level, magnetic, forcing, 1,
              grid.Nlevp1(), 3, 3, 1, 1, &work);
  EXPECT_DOUBLE_EQ(work.qteaur(3, 1), -6.9999992739630616e+08);
  const double qn2p = work.qn2p(4, 3, 1);
  EXPECT_GT(qn2p, 0.0);
  EXPECT_GT(work.qo2p(4, 3, 1), 0.0);
  EXPECT_DOUBLE_EQ(work.qnp(4, 3, 1), (0.22 / 0.7) * qn2p);
  EXPECT_DOUBLE_EQ(work.qtef(4, 3, 1), 1.57 * qn2p);
  // The low-latitude column was untouched by the second call.
  EXPECT_DOUBLE_EQ(work.qo2p(4, 3, 18), 0.0);
}

TEST(AuroralPrecipitation, BionAndCionMatchFortran) {
  const double si_raw[3] = {0.2, 1.5, 8.0};
  const std::span<const double> si(si_raw, 3);
  double so[3] = {};
  tiegcm::Bion(si, so);
  EXPECT_DOUBLE_EQ(so[0], 3.9259483116029004e-2);
  EXPECT_DOUBLE_EQ(so[1], 2.7497876837276047e-1);
  EXPECT_DOUBLE_EQ(so[2], 1.6809452614570169e-3);
  tiegcm::Cion(si, so, 2.5);
  EXPECT_DOUBLE_EQ(so[0], 5.7629925104030408e-2);
  EXPECT_DOUBLE_EQ(so[1], 5.2740840218975049e-1);
  EXPECT_DOUBLE_EQ(so[2], 6.3795088928346441e-2);
  tiegcm::Cion(si, so, 0.05);
  EXPECT_DOUBLE_EQ(so[0], 0.0);
  EXPECT_DOUBLE_EQ(so[1], 0.0);
  EXPECT_DOUBLE_EQ(so[2], 0.0);
}

TEST(SapsDrift, MatchesFortranSpline) {
  const char* env = std::getenv("TIEGCM_DATA");
  const std::filesystem::path root =
      (env != nullptr && env[0] != '\0')
          ? std::filesystem::path(env)
          : std::filesystem::path(std::getenv("HOME")) / "data" / "TIEGCM-Data";
  const std::filesystem::path path = root / "subaur_data.nc";
  if (!std::filesystem::exists(path)) GTEST_SKIP() << "缺少 " << path;
  auto table = tiegcm::SapsTable::Load(path);
  ASSERT_TRUE(table.has_value()) << table.error();
  const tiegcm::SapsDrift node = table->Drift(12.0, 2.0, 3.0);
  EXPECT_DOUBLE_EQ(node.north, 6.8579999999999998e1);
  EXPECT_DOUBLE_EQ(node.east, -9.7420000000000002e1);
  EXPECT_DOUBLE_EQ(node.vertical, 1.4368000000000001e2);
  const tiegcm::SapsDrift off = table->Drift(12.25, 2.1, 3.4);
  EXPECT_DOUBLE_EQ(off.north, 8.1754726079344195e1);
  EXPECT_DOUBLE_EQ(off.east, -1.5811485965735636e2);
  EXPECT_DOUBLE_EQ(off.vertical, 1.2967151770242501e2);
}

TEST(ApplyAurora, GameraFloorsEnergyAndFluxThenRewritesEflux) {
  const Grid grid = CoarseGrid();
  State state(grid);
  ThermalWorkspace work(grid, 1, grid.Nlonp4(), 1, grid.Nlat());
  const DerivedConstants constants(grid, 30, 0);
  OplusMagnetic magnetic(grid);
  magnetic.rlatm(3, 18) = 71.0 * kPi / 180.0;
  magnetic.rlonm(3, 18) = 0.0;
  AuroraForcing forcing;
  forcing.power = 18.0;
  forcing.ctpoten = 30.0;
  forcing.by_imf = 0.0;
  forcing.heelis = true;
  forcing.sunlon_rad = 0.0;
  std::vector<double> geng(
      static_cast<std::size_t>(grid.Nlonp4()) * grid.Nlat(), 0.0);
  std::vector<double> gflx(geng.size(), 0.0);
  const std::size_t slot =
      static_cast<std::size_t>(18 - 1) * grid.Nlonp4() + (3 - 1);
  geng[slot] = 0.001;
  gflx[slot] = 4.0;
  forcing.gamera = true;
  forcing.gamera_geng = geng.data();
  forcing.gamera_gflx = gflx.data();
  ApplyAurora(constants, grid, state, state.itp, magnetic, forcing, 1,
              grid.Nlevp1(), 3, 3, 18, 18, &work);
  EXPECT_DOUBLE_EQ(work.alfa(3, 18), 0.01);
  EXPECT_DOUBLE_EQ(work.nflux(3, 18), 4.0);
  EXPECT_DOUBLE_EQ(work.eflux(3, 18), 4.0 * 3.204e-9 * 0.01);
}

}  // namespace
