// Unit tests for magdyn derived fields, lamdas conductivity/drag, and ionvel ExB drift.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "apex.h"
#include "conductivity.h"
#include "amie_fac.h"
#include "dyndiag.h"
#include "field.h"
#include "grid.h"
#include "ionvel.h"
#include "mag_geometry.h"
#include "mag_grid.h"
#include "magfield.h"
#include "state.h"
#include "test_data.h"

namespace {

using tiegcm::testing::kPi;

constexpr int kNlev = 13;  // 90..210 km, step 10 km

// 1D (height) synthetic atmospheric/ionospheric profile driving lamdas/ionvel kernels.
struct Profile {
  std::vector<double> ntot, o2, o1, he, n2, tn, ti, te, xnmbar;
  std::vector<double> op, o2p, nplus, n2p, nop, ne;
};

Profile MakeProfile() {
  Profile p;
  p.ntot = {4.0e13, 1.5e13, 6.5e12, 3.0e12, 1.5e12, 8.0e11, 4.5e11,
            2.6e11, 1.6e11, 1.0e11, 6.5e10, 4.2e10, 2.8e10};
  p.o2 = {0.230, 0.200, 0.140, 0.090, 0.050, 0.030, 0.015, 0.008, 0.004, 0.002,
          0.001, 0.0005, 0.0002};
  p.o1 = {0.030, 0.070, 0.150, 0.280, 0.450, 0.600, 0.720, 0.800, 0.850, 0.870,
          0.860, 0.830, 0.790};
  p.he = {1e-4, 3e-4, 1e-3, 3e-3, 6e-3, 1.0e-2, 1.5e-2, 2.2e-2, 3.0e-2, 4.0e-2,
          5.5e-2, 7.5e-2, 0.10};
  p.tn = {185, 200, 230, 300, 380, 470, 560, 640, 700, 750, 790, 820, 850};
  p.te = {200, 230, 280, 360, 480, 620, 760, 900, 1020, 1120, 1200, 1260, 1300};
  p.op = {1e2, 1e3, 5e3, 2e4, 8e4, 1.5e5, 2.3e5, 2.9e5, 3.2e5, 3.0e5, 2.6e5,
          2.1e5, 1.6e5};
  p.o2p = {3e4, 8e4, 1.0e5, 8e4, 5e4, 3e4, 1.8e4, 1e4, 6e3, 3.5e3, 2e3, 1.2e3,
           700};
  p.nop = {5e4, 1.2e5, 1.0e5, 6e4, 3e4, 1.5e4, 8e3, 5e3, 3e3, 2e3, 1.2e3, 800,
           500};
  p.n2p = {1e3, 3e3, 4e3, 3e3, 2e3, 1e3, 600, 350, 200, 120, 70, 40, 25};
  p.nplus = {1, 5, 10, 30, 80, 200, 400, 700, 1000, 1300, 1600, 1900, 2100};

  p.ti = p.tn;
  p.n2.resize(kNlev);
  p.xnmbar.resize(kNlev);
  p.ne.resize(kNlev);
  for (int k = 0; k < kNlev; ++k) {
    p.n2[k] = 1.0 - p.o2[k] - p.o1[k] - p.he[k];
    const double mbar = 1.0 / (p.o2[k] / 32.0 + p.o1[k] / 16.0 +
                               p.he[k] / 4.0 + p.n2[k] / 28.0);
    p.xnmbar[k] = p.ntot[k] * mbar;  // xnmbar = n_total * mbar
    p.ne[k] = p.op[k] + p.o2p[k] + p.nplus[k] + p.n2p[k] + p.nop[k];
  }
  return p;
}

// Tile a 1D profile across columns into a flat (k,i) array.
void Tile(const std::vector<double>& col, int nlon, std::vector<double>& out) {
  out.assign(static_cast<std::size_t>(kNlev) * nlon, 0.0);
  for (int i = 0; i < nlon; ++i)
    for (int k = 0; k < kNlev; ++k)
      out[static_cast<std::size_t>(k) * nlon + i] = col[k];
}

tiegcm::ConductivityInput BuildCondInput(const tiegcm::MagFieldDerived& m,
                                         const Profile& p, int jrow,
                                         const std::vector<int>& cols) {
  const int nlon = static_cast<int>(cols.size());
  tiegcm::ConductivityInput in;
  in.nlev = kNlev;
  in.nlon = nlon;
  in.colfac = 1.5;
  in.dipmin = tiegcm::DipminFromNlat(m.nlat);
  std::vector<std::pair<const std::vector<double>*, std::vector<double>*>> map = {
      {&p.tn, &in.tn},         {&p.xnmbar, &in.xnmbar}, {&p.o2, &in.o2},
      {&p.o1, &in.o1},         {&p.he, &in.he},         {&p.n2, &in.n2},
      {&p.ti, &in.ti},         {&p.te, &in.te},         {&p.o2p, &in.o2p},
      {&p.op, &in.op},         {&p.nplus, &in.nplus},   {&p.n2p, &in.n2p},
      {&p.nop, &in.nop}};
  for (const auto& [src, dst] : map) Tile(*src, nlon, *dst);

  in.Etot.assign(static_cast<std::size_t>(kNlev) * nlon, 0.1);
  in.bmod2.resize(nlon);
  in.dipmag.resize(nlon);
  in.csdec.resize(nlon);
  in.sndec.resize(nlon);
  in.sn2dec.resize(nlon);
  in.rlatm.resize(nlon);
  for (int c = 0; c < nlon; ++c) {
    const std::size_t x = m.Idx(cols[c], jrow);
    in.bmod2[c] = m.bmod2[x];
    in.dipmag[c] = m.dipmag[x];
    in.csdec[c] = m.csdec[x];
    in.sndec[c] = m.sndec[x];
    in.sn2dec[c] = m.sn2dec[x];
    in.rlatm[c] = m.rlatm[x];
  }
  return in;
}

double RelErr(double a, double b) {
  return (b == 0.0) ? std::fabs(a) : std::fabs(a - b) / std::fabs(b);
}

// Assembling magnetic geometry/field/conductivity inputs is expensive (72x144
// apxparm), so build once per binary and share the read-only context across
// tests. The grid comes from Grid::FromSpec with no external data file dependency.
struct ConductivityContext {
  tiegcm::MagneticGeometry geom;
  tiegcm::MagFieldDerived magfield;
  int jrow = 54;  // ~43.75 deg N mid-latitude
  std::vector<int> cols = {10, 30, 50, 70, 90, 110};
  tiegcm::ConductivityInput cond_input;
  tiegcm::ConductivityResult cond_result;
};

const ConductivityContext& Context() {
  static const ConductivityContext ctx = [] {
    tiegcm::ApexFortranBackend apex;
    const tiegcm::Grid grid = *tiegcm::testing::LoadOneDayGrid();
    const tiegcm::MagneticGrid mag = tiegcm::MagneticGrid::FromGrid(grid);
    const double date = 2002.0 + 81.0 / 366.0;

    ConductivityContext c;
    c.geom = *tiegcm::SetupMagneticGeometry(date, grid, mag, apex, /*dynamo=*/1);
    c.magfield = tiegcm::DeriveMagField(c.geom);
    const Profile profile = MakeProfile();
    c.cond_input = BuildCondInput(c.magfield, profile, c.jrow, c.cols);
    c.cond_result = tiegcm::LamdasColumn(c.cond_input);
    return c;
  }();
  return ctx;
}

// ExB drift input (magnetic grid): synthetic electric field growing linearly with altitude.
tiegcm::IonVelInput MakeIonvelInput(const tiegcm::MagneticGeometry& g, int jrow,
                                    const std::vector<int>& cols) {
  const int nlon = static_cast<int>(cols.size());
  tiegcm::IonVelInput in;
  in.nlev = kNlev;
  in.nlon = nlon;
  in.re = 6.37122e8;
  in.z.resize(static_cast<std::size_t>(kNlev) * nlon);
  for (int i = 0; i < nlon; ++i)
    for (int k = 0; k < kNlev; ++k)
      in.z[static_cast<std::size_t>(k) * nlon + i] = (90.0 + 10.0 * k) * 1.0e5;
  for (auto* v : {&in.ex, &in.ey, &in.ez})
    v->assign(static_cast<std::size_t>(kNlev) * nlon, 0.0);
  for (int i = 0; i < nlon; ++i)
    for (int k = 0; k < kNlev; ++k) {
      const std::size_t c = static_cast<std::size_t>(k) * nlon + i;
      in.ex[c] = 0.02 * (1.0 + k) * (1.0 + 0.1 * i);
      in.ey[c] = 0.01 * (1.0 + k);
      in.ez[c] = 1.0e-3 * k;
    }
  for (auto* v : {&in.rjac11, &in.rjac21, &in.rjac12, &in.rjac22, &in.xb, &in.yb,
                  &in.zb, &in.bmod})
    v->resize(nlon);
  for (int c = 0; c < nlon; ++c) {
    const int i = cols[c];
    const std::size_t gg = g.Geo(i, jrow);
    in.rjac11[c] = g.rjac[g.RjacIdx(i, jrow, 1, 1)];
    in.rjac21[c] = g.rjac[g.RjacIdx(i, jrow, 2, 1)];
    in.rjac12[c] = g.rjac[g.RjacIdx(i, jrow, 1, 2)];
    in.rjac22[c] = g.rjac[g.RjacIdx(i, jrow, 2, 2)];
    in.xb[c] = g.xb[gg];
    in.yb[c] = g.yb[gg];
    in.zb[c] = g.zb[gg];
    in.bmod[c] = g.bmod[gg];
  }
  return in;
}

}  // namespace

TEST(ConductivityMagField, DerivedFieldIsSelfConsistent) {
  const auto& ctx = Context();
  const tiegcm::MagFieldDerived& m = ctx.magfield;
  const double dipmin = tiegcm::DipminFromNlat(m.nlat);
  for (int j = 1; j <= m.nlat; ++j) {
    for (int i = 1; i <= m.nlon; ++i) {
      const std::size_t x = m.Idx(i, j);
      const std::size_t gg = ctx.geom.Geo(i, j);
      EXPECT_NEAR(m.bmod2[x], ctx.geom.bmod[gg], 1e-15) << "bmod2 != geom.bmod";
      EXPECT_GE(m.dipmag[x], -kPi / 2);
      EXPECT_LE(m.dipmag[x], kPi / 2) << "dipmag 超出 ±π/2";
      EXPECT_NEAR(m.sndec[x] * m.sndec[x] + m.csdec[x] * m.csdec[x], 1.0, 1e-12)
          << "sndec^2+csdec^2 != 1";
      const double nrm =
          m.bx[x] * m.bx[x] + m.by[x] * m.by[x] + m.bz[x] * m.bz[x];
      EXPECT_NEAR(nrm, 1.0, 1e-12) << "bx/by/bz 非单位向量";
      EXPECT_GE(std::fabs(m.bz[x]), dipmin - 1e-12)
          << "|bz| < dipmin（截断失效）";
      EXPECT_NEAR(m.rlatm[x], ctx.geom.alatm[gg], 1e-15) << "rlatm != alatm";
    }
  }
}

TEST(ConductivityLamdas, PositiveAndInPhysicalRange) {
  const auto& ctx = Context();
  const int nlon = ctx.cond_input.nlon;
  const tiegcm::ConductivityResult& r = ctx.cond_result;
  double ped_max = 0.0, hall_max = 0.0;
  int ped_argmax = -1;
  for (int i = 0; i < nlon; ++i) {
    for (int k = 0; k < kNlev - 1; ++k) {
      const std::size_t h = static_cast<std::size_t>(k) * nlon + i;
      ASSERT_GE(r.ped[h], 0.0);
      ASSERT_TRUE(std::isfinite(r.ped[h]));
      ASSERT_GE(r.hall[h], 1e-20);
      ASSERT_TRUE(std::isfinite(r.hall[h])) << "hall 低于下限/非有限";
      ASSERT_GE(r.Q1[h], 0.0);
      ASSERT_GE(r.Q2[h], 0.0) << "Q1/Q2 负";
      if (r.ped[h] > ped_max) {
        ped_max = r.ped[h];
        ped_argmax = k;
      }
      hall_max = std::max(hall_max, r.hall[h]);
    }
    for (int k = 0; k < kNlev; ++k) {
      const std::size_t f = static_cast<std::size_t>(k) * nlon + i;
      ASSERT_GE(r.lamda1[f], 0.0);
      ASSERT_TRUE(std::isfinite(r.lamda1[f]));
      ASSERT_GT(r.lxx[f], 0.0);
      ASSERT_GT(r.lyy[f], 0.0) << "lxx/lyy 非正";
    }
  }
  EXPECT_GT(ped_max, 1e-5);
  EXPECT_LT(ped_max, 1e-2) << "Pedersen 峰值不在 1e-5..1e-2 S/m";
  EXPECT_GT(hall_max, 1e-5);
  EXPECT_LT(hall_max, 5e-2) << "Hall 峰值不在 1e-5..5e-2 S/m";
  // Pedersen peak must lie in an interior layer (not boundary-extrapolated).
  EXPECT_GT(ped_argmax, 0);
  EXPECT_LT(ped_argmax, kNlev - 2);
}

// Exact linearity: scaling all charged species densities by f must scale
// ped/hall/lamda1/lxx by exactly f.
TEST(ConductivityLamdas, DensityScalingIsExactlyLinear) {
  const auto& ctx = Context();
  const int nlon = ctx.cond_input.nlon;
  const tiegcm::ConductivityResult& r = ctx.cond_result;
  constexpr double f = 3.0;
  tiegcm::ConductivityInput scaled = ctx.cond_input;
  for (auto* v : {&scaled.op, &scaled.o2p, &scaled.nplus, &scaled.n2p,
                  &scaled.nop}) {
    for (double& x : *v) x *= f;
  }
  const tiegcm::ConductivityResult rs = tiegcm::LamdasColumn(scaled);
  double rel = 0.0;
  for (std::size_t x = 0; x < rs.ped.size(); ++x) {
    if (x < static_cast<std::size_t>(kNlev - 1) * nlon) {
      rel = std::max(rel, RelErr(rs.ped[x], r.ped[x] * f));
      rel = std::max(rel, RelErr(rs.hall[x], r.hall[x] * f));
    }
    rel = std::max(rel, RelErr(rs.lamda1[x], r.lamda1[x] * f));
    rel = std::max(rel, RelErr(rs.lxx[x], r.lxx[x] * f));
  }
  EXPECT_LT(rel, 1e-12) << "带电粒子密度线性标度失败，相对误差 " << rel;
}

// Collisionless quasi-neutral limit: zero neutral density -> nu=0 -> ped=0 and hall cancels.
TEST(ConductivityLamdas, CollisionlessLimitVanishes) {
  const auto& ctx = Context();
  tiegcm::ConductivityInput in = ctx.cond_input;
  for (auto* v : {&in.o2, &in.o1, &in.he, &in.n2}) {
    std::fill(v->begin(), v->end(), 0.0);
  }
  const tiegcm::ConductivityResult r = tiegcm::LamdasColumn(in);
  const std::size_t nh = static_cast<std::size_t>(kNlev - 1) * in.nlon;
  for (std::size_t x = 0; x < nh; ++x) {
    EXPECT_DOUBLE_EQ(r.ped[x], 0.0) << "无碰撞时 ped 应为 0";
    // hall numerator is (ne - sum(ion)), cancelling under quasi-neutrality;
    // only floating-point residual remains (far smaller than physical ~1e-3).
    EXPECT_LT(std::fabs(r.hall[x]), 1e-15)
        << "无碰撞时 hall 应相消为零，实为 " << r.hall[x];
  }
}

TEST(ConductivityIonvel, ExBDriftIsPerpendicularToB) {
  const auto& ctx = Context();
  const tiegcm::IonVelInput in =
      MakeIonvelInput(ctx.geom, ctx.jrow, ctx.cols);
  const int nlon = in.nlon;
  const tiegcm::IonVelResult r = tiegcm::IonvelColumn(in);
  double perp = 0.0, vmax = 0.0;
  for (int i = 0; i < nlon; ++i) {
    for (int k = 0; k < kNlev; ++k) {
      const std::size_t c = static_cast<std::size_t>(k) * nlon + i;
      ASSERT_TRUE(std::isfinite(r.ui[c]) && std::isfinite(r.vi[c]) &&
                  std::isfinite(r.wi[c]))
          << "ionvel 漂移非有限";
      // Drift is perpendicular to B: ui*yb + vi*xb + wi*(-zb) == 0
      // (geographic East/North/Up vs East=yb, North=xb, Up=-zb).
      const double dot =
          r.ui[c] * in.yb[i] + r.vi[c] * in.xb[i] - r.wi[c] * in.zb[i];
      const double scale =
          (std::fabs(r.ui[c]) + std::fabs(r.vi[c]) + std::fabs(r.wi[c])) *
              (std::fabs(in.xb[i]) + std::fabs(in.yb[i]) + std::fabs(in.zb[i])) +
          1e-30;
      perp = std::max(perp, std::fabs(dot) / scale);
      vmax = std::max(vmax, std::fabs(r.ui[c]));
      EXPECT_GE(r.Etot[c], 0.0) << "Etot 负";
    }
  }
  EXPECT_LT(perp, 1e-12) << "ExB 漂移未垂直于 B，相对残差 " << perp;
  EXPECT_GT(vmax, 0.0);
  EXPECT_LT(vmax, 1.0e8) << "漂移量级异常 |ui|max=" << vmax << " cm/s";
}

// ExB drift is strictly linear in electric field: E -> 2E must yield v -> 2v.
TEST(ConductivityIonvel, DriftIsLinearInElectricField) {
  const auto& ctx = Context();
  const tiegcm::IonVelInput in =
      MakeIonvelInput(ctx.geom, ctx.jrow, ctx.cols);
  const tiegcm::IonVelResult r = tiegcm::IonvelColumn(in);
  tiegcm::IonVelInput dbl = in;
  for (auto* v : {&dbl.ex, &dbl.ey, &dbl.ez})
    for (double& x : *v) x *= 2.0;
  const tiegcm::IonVelResult rd = tiegcm::IonvelColumn(dbl);
  double linrel = 0.0;
  for (std::size_t c = 0; c < rd.ui.size(); ++c) {
    if (r.ui[c] != 0.0) {
      linrel = std::max(linrel,
                        std::fabs(rd.ui[c] - 2.0 * r.ui[c]) / std::fabs(r.ui[c]));
    }
    if (r.vi[c] != 0.0) {
      linrel = std::max(linrel,
                        std::fabs(rd.vi[c] - 2.0 * r.vi[c]) / std::fabs(r.vi[c]));
    }
  }
  EXPECT_LT(linrel, 1e-12) << "ExB 漂移对 E 非线性，相对残差 " << linrel;
}

// Zero electric field -> zero drift.
TEST(ConductivityIonvel, ZeroFieldGivesZeroDrift) {
  const auto& ctx = Context();
  tiegcm::IonVelInput zero = MakeIonvelInput(ctx.geom, ctx.jrow, ctx.cols);
  std::fill(zero.ex.begin(), zero.ex.end(), 0.0);
  std::fill(zero.ey.begin(), zero.ey.end(), 0.0);
  std::fill(zero.ez.begin(), zero.ez.end(), 0.0);
  const tiegcm::IonVelResult rz = tiegcm::IonvelColumn(zero);
  for (const double v : rz.ui) EXPECT_DOUBLE_EQ(v, 0.0) << "零电场时 ui 应为 0";
  for (const double v : rz.Etot)
      EXPECT_DOUBLE_EQ(v, 0.0) << "零电场时 Etot 应为 0";
}

// Per-latitude dyndiag kernel (AMIE configuration; not called when E=0). Three
// hand-computed columns, with expected values independently cross-checked by a
// Python transcription in Docker (runs/oneday/check_dyndiag.py):
//   Col A: dip=pi/2, sndec=0 (tm1=tm2=1, tm3=0), s1=2, un=3, vn=4, ui=5, vi=6,
//          bmod=0.5 -> qwind0=-26.5, qamie0=30.5 (binary exact, differing only
//          by 1e-9/1e-11 decimal scaling).
//   Col B: dip=asin(0.5), sndec=0.6/csdec=0.8 (tm1=0.52, tm2=0.73, tm3=0.36),
//          s1=1, un=1, vn=2, ui=3, vi=4, bmod=2 -> qwind0=-82.52, qamie0=400.
//   Col C: dip=0 (fails guard), all 0.
// Constant dz = 1000 cm: interior levels *1e-9; top level is the column integral
// over (nlev-1) levels *1e-11.
TEST(DyndiagLatitude, HandComputedColumnsMatchFormulas) {
  const tiegcm::Grid grid = *tiegcm::testing::LoadOneDayGrid();
  tiegcm::State state(grid);
  const int nlev = grid.Nlevp1();
  const int ncalc = nlev - 1;
  const int lon0 = 3, lon1 = 5, lat = 40;
  const int itp = state.itp;
  const int itc = state.itc;
  for (int k = 1; k <= nlev; ++k) {
    // Col A (i=3) and Col C (i=5): same neutral/ion inputs, differing only in dipmag.
    for (const int i : {lon0, lon1}) {
      state.ped(k, i, lat) = 2.0;
      state.hall(k, i, lat) = 0.0;
      state.un(k, i, lat, itp) = 3.0;
      state.vn(k, i, lat, itp) = 4.0;
      state.ui(k, i, lat) = 5.0;
      state.vi(k, i, lat) = 6.0;
      state.z(k, i, lat, itc) = k * 1000.0;
    }
    // Col B (i=4): full coupling.
    state.ped(k, lon0 + 1, lat) = 1.0;
    state.hall(k, lon0 + 1, lat) = 0.0;
    state.un(k, lon0 + 1, lat, itp) = 1.0;
    state.vn(k, lon0 + 1, lat, itp) = 2.0;
    state.ui(k, lon0 + 1, lat) = 3.0;
    state.vi(k, lon0 + 1, lat) = 4.0;
    state.z(k, lon0 + 1, lat, itc) = k * 1000.0;
  }
  tiegcm::DyndiagMagColumn mag;
  mag.bmod = {0.5, 2.0, 0.5};
  mag.dipmag = {kPi / 2.0, std::asin(0.5), 0.0};
  mag.sndec = {0.0, 0.6, 0.0};
  mag.csdec = {1.0, 0.8, 1.0};
  mag.sn2dec = {0.0, 0.36, 0.0};
  auto mkvol = [&]() {
    return tiegcm::Field<3>(std::array<int, 3>{1, lon0 - 2, lat - 2},
                            std::array<int, 3>{nlev, lon1 + 2, lat + 2});
  };
  tiegcm::Field<3> qamie = mkvol();
  tiegcm::Field<3> qwind = mkvol();
  tiegcm::Field<3> ped = mkvol();
  tiegcm::Field<3> hall = mkvol();
  tiegcm::Field<3> qjoule = mkvol();
  tiegcm::Field<3> work = mkvol();
  tiegcm::Field<3> wtot = mkvol();
  tiegcm::Field<3> fwindu = mkvol();
  tiegcm::Field<3> fwindv = mkvol();
  tiegcm::Field<3> famieu = mkvol();
  tiegcm::Field<3> famiev = mkvol();
  tiegcm::Field<3> qjitn(std::array<int, 3>{1, lon0 - 2, lat - 2},
                         std::array<int, 3>{nlev, lon1 + 2, lat + 2});
  qjitn.Fill(7.0);
  tiegcm::DyndiagSecOutputs out;
  out.qamie_sec = &qamie;
  out.qwind_sec = &qwind;
  out.ped_sec = &ped;
  out.hall_sec = &hall;
  out.qjoule_sec = &qjoule;
  out.work_sec = &work;
  out.wtot_sec = &wtot;
  out.fwindu_sec = &fwindu;
  out.fwindv_sec = &fwindv;
  out.famieu_sec = &famieu;
  out.famiev_sec = &famiev;
  tiegcm::DyndiagLatitude(state, itp, itc, mag, 1, nlev, lon0, lon1, lat,
                          qjitn, &out);
  // Col A: interior and top levels (expected values for extended fields also
  // verified by independent Python script runs/oneday/check_dyndiag_ext.py).
  for (int k = 1; k <= ncalc; ++k) {
    EXPECT_DOUBLE_EQ(qwind(k, lon0, lat), -2.65e-8);
    EXPECT_DOUBLE_EQ(qamie(k, lon0, lat), 3.05e-8);
    EXPECT_DOUBLE_EQ(wtot(k, lon0, lat), 1.1e-8);
    EXPECT_DOUBLE_EQ(work(k, lon0, lat), 7e-9);
    EXPECT_DOUBLE_EQ(fwindu(k, lon0, lat), -4e-8);
    EXPECT_DOUBLE_EQ(fwindv(k, lon0, lat), 3e-8);
    EXPECT_DOUBLE_EQ(famieu(k, lon0, lat), 6e-8);
    EXPECT_DOUBLE_EQ(famiev(k, lon0, lat), -5e-8);
    EXPECT_DOUBLE_EQ(ped(k, lon0, lat), 2.0);
    EXPECT_DOUBLE_EQ(hall(k, lon0, lat), 0.0);
    EXPECT_DOUBLE_EQ(qjoule(k, lon0, lat), 7.0);
  }
  EXPECT_NEAR(qwind(nlev, lon0, lat), ncalc * -2.65e-7, 1.0e-18);
  EXPECT_NEAR(qamie(nlev, lon0, lat), ncalc * 3.05e-7, 1.0e-18);
  EXPECT_NEAR(wtot(nlev, lon0, lat), ncalc * 1.1e-7, 1.0e-18);
  EXPECT_NEAR(work(nlev, lon0, lat), ncalc * 7e-8, 1.0e-18);
  // Top-level ped/hall are height-integrated conductances: dz=1000 / s1=2 -> 20 per layer.
  EXPECT_NEAR(ped(nlev, lon0, lat), ncalc * 20.0, 1.0e-9);
  EXPECT_DOUBLE_EQ(hall(nlev, lon0, lat), 0.0);
  // Top level of qjoule is unassigned in Fortran; stays 0 in C++.
  EXPECT_DOUBLE_EQ(qjoule(nlev, lon0, lat), 0.0);
  // Col B: tm3 fully active.
  for (int k = 1; k <= ncalc; ++k) {
    EXPECT_DOUBLE_EQ(qwind(k, lon0 + 1, lat), -8.252e-8);
    EXPECT_DOUBLE_EQ(qamie(k, lon0 + 1, lat), 4.0e-7);
    EXPECT_DOUBLE_EQ(wtot(k, lon0 + 1, lat), 3.56e-7);
    EXPECT_DOUBLE_EQ(work(k, lon0 + 1, lat), 3.852e-8);
    EXPECT_DOUBLE_EQ(fwindu(k, lon0 + 1, lat), -2.72e-8);
    // 4.0000000000000038e-10: short literal 4e-10 rounds to the adjacent
    // double (...001); Fortran's evaluation order (actual (1-sn2) + left
    // associativity) yields ...038, verified by same-order Python
    // (runs/oneday/check_dyndiag_ext.py notes the short-literal pitfall).
    EXPECT_DOUBLE_EQ(fwindv(k, lon0 + 1, lat), 4.0000000000000038e-10);
    EXPECT_DOUBLE_EQ(famieu(k, lon0 + 1, lat), 1.6e-7);
    EXPECT_DOUBLE_EQ(famiev(k, lon0 + 1, lat), -1.2e-7);
  }
  EXPECT_NEAR(qwind(nlev, lon0 + 1, lat), ncalc * -8.252e-7, 1.0e-18);
  EXPECT_NEAR(qamie(nlev, lon0 + 1, lat), ncalc * 4.0e-6, 1.0e-18);
  // Col C: fails guard, all 0 (including top level); ped/hall/qjoule copies are unaffected by guard.
  for (int k = 1; k <= nlev; ++k) {
    EXPECT_EQ(qwind(k, lon1, lat), 0.0);
    EXPECT_EQ(qamie(k, lon1, lat), 0.0);
    EXPECT_EQ(wtot(k, lon1, lat), 0.0);
    EXPECT_EQ(work(k, lon1, lat), 0.0);
    EXPECT_EQ(fwindu(k, lon1, lat), 0.0);
    EXPECT_EQ(famieu(k, lon1, lat), 0.0);
  }
  for (int k = 1; k <= ncalc; ++k) {
    EXPECT_DOUBLE_EQ(ped(k, lon1, lat), 2.0);
    EXPECT_DOUBLE_EQ(qjoule(k, lon1, lat), 7.0);
  }
}

// GAMERA clamp (ionvel.F:104-110): when gamera_clamp is on, clamp ui/vi to
// +/-2000 m/s (i.e. +/-200000 cm/s) while leaving wi and Etot untouched; when off, keep unchanged.
TEST(ConductivityIonvel, GameraClampLimitsUiViToTwoKmPerSecond) {
  const auto& ctx = Context();
  tiegcm::IonVelInput in = MakeIonvelInput(ctx.geom, ctx.jrow, ctx.cols);
  // Baseline max|u,v| ~0.78 cm/s (linear); scaling by 1e6 far exceeds 2 km/s (+/-200000 cm/s).
  for (auto* v : {&in.ex, &in.ey, &in.ez})
    for (double& x : *v) x *= 1.0e6;
  const tiegcm::IonVelResult plain = tiegcm::IonvelColumn(in);
  bool over = false;
  for (const double v : plain.ui)
    if (std::fabs(v) > 200000.0) over = true;
  for (const double v : plain.vi)
    if (std::fabs(v) > 200000.0) over = true;
  EXPECT_TRUE(over) << "放大 500 倍仍没超 2 km/s，钳位测了个寂寞";
  tiegcm::IonVelInput clamped_in = in;
  clamped_in.gamera_clamp = true;
  const tiegcm::IonVelResult clamped = tiegcm::IonvelColumn(clamped_in);
  ASSERT_EQ(clamped.ui.size(), plain.ui.size());
  for (std::size_t c = 0; c < clamped.ui.size(); ++c) {
    EXPECT_LE(std::fabs(clamped.ui[c]), 200000.0) << "ui 未钳 @c=" << c;
    EXPECT_LE(std::fabs(clamped.vi[c]), 200000.0) << "vi 未钳 @c=" << c;
    // wi and Etot are not clamped: bit-identical to the unclamped run.
    EXPECT_DOUBLE_EQ(clamped.wi[c], plain.wi[c]) << "wi 被钳了 @c=" << c;
    EXPECT_DOUBLE_EQ(clamped.Etot[c], plain.Etot[c]) << "Etot 被钳了 @c=" << c;
    // Grid points within bounds remain unchanged before and after clamping.
    if (std::fabs(plain.ui[c]) <= 200000.0) {
      EXPECT_DOUBLE_EQ(clamped.ui[c], plain.ui[c]) << "未超也变了 @c=" << c;
    } else {
      EXPECT_DOUBLE_EQ(clamped.ui[c],
                       plain.ui[c] > 0 ? 200000.0 : -200000.0)
          << "超限钳位值不对 @c=" << c;
    }
  }
}

// FAC from amieoutput.F:24-50: when fwindu is linear, divergence is constant,
// and when fwindv is 0 the meridional term vanishes.
// Hand value: ((i+1-(i-1))/0.1)/((2*6.481e6*0.5)/(-1)) = 20/-6.481e6.
TEST(AmieFac, LinearCurrentGivesConstantDivergenceOverDenominator) {
  const int lon0 = 3, lon1 = 5, lat = 40, nlev = 2;
  auto mkvol = [&]() {
    return tiegcm::Field<3>(std::array<int, 3>{1, lon0 - 2, lat - 2},
                            std::array<int, 3>{nlev, lon1 + 2, lat + 2});
  };
  tiegcm::Field<3> fwindu = mkvol(), fwindv = mkvol(), famieu = mkvol(),
                   famiev = mkvol(), fwind = mkvol(), famie = mkvol();
  for (int j = lat - 2; j <= lat + 2; ++j) {
    for (int i = lon0 - 2; i <= lon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        fwindu(k, i, j) = i;
        fwindv(k, i, j) = 0.0;
        famieu(k, i, j) = 2 * i;
        famiev(k, i, j) = 0.0;
      }
    }
  }
  std::vector<double> dip(3, M_PI / 2.0);
  tiegcm::AmieFacInputs fac;
  fac.fwindu_sec = &fwindu;
  fac.fwindv_sec = &fwindv;
  fac.famieu_sec = &famieu;
  fac.famiev_sec = &famiev;
  fac.dipmag_col = &dip;
  fac.sn_jm1 = 0.5;
  fac.sn_j = 0.5;
  fac.sn_jp1 = 0.5;
  fac.dlamda = 0.1;
  fac.dphi = 0.1;
  fac.nlat = 72;
  fac.lat0 = 1;
  fac.lat1 = 72;
  tiegcm::AmieFacLatitude(fac, 1, nlev, lon0, lon1, lat, &fwind, &famie);
  const double denom = (2.0 * 6.481e6 * 0.5) / (-1.0);
  for (int i = lon0; i <= lon1; ++i) {
    for (int k = 1; k <= nlev; ++k) {
      EXPECT_DOUBLE_EQ(fwind(k, i, lat), 20.0 / denom);
      EXPECT_DOUBLE_EQ(famie(k, i, lat), 40.0 / denom);
    }
  }
  // Evaluation order X/A/B (left-associative in amieoutput.F): at dip=1.0,
  // sin^2=0.708; misreading as X/(A/B) gives -2.597e-6 instead of -3.667e-6
  // (independently verified in Python). The dip=pi/2 cases above have sin^2=1,
  // hiding the distinction.
  for (double& d : dip) d = 1.0;
  fwind.Fill(0.0);
  famie.Fill(0.0);
  tiegcm::AmieFacLatitude(fac, 1, nlev, lon0, lon1, lat, &fwind, &famie);
  for (int i = lon0; i <= lon1; ++i) {
    for (int k = 1; k <= nlev; ++k) {
      EXPECT_DOUBLE_EQ(fwind(k, i, lat), -3.6673201844719062e-06);
      EXPECT_DOUBLE_EQ(famie(k, i, lat), -7.3346403689438124e-06);
    }
  }
  // Points with |dip|<=0.55 remain 0 (production zeroes the field before each FAC pass; same here).
  dip[1] = 0.1;
  fwind.Fill(0.0);
  famie.Fill(0.0);
  tiegcm::AmieFacLatitude(fac, 1, nlev, lon0, lon1, lat, &fwind, &famie);
  EXPECT_DOUBLE_EQ(fwind(1, lon0 + 1, lat), 0.0);
  EXPECT_DOUBLE_EQ(famie(1, lon0 + 1, lat), 0.0);
  // South pole row: (f(2)-f(1))/re/dphi, where f(1) is 0 skipped by the main loop.
  fwind(1, lon0, 2) = 3.0;
  fwind(2, lon0, 2) = 5.0;
  famie(1, lon0, 2) = 6.0;
  famie(2, lon0, 2) = 10.0;
  tiegcm::AmieFacInputs pole = fac;
  pole.lat0 = 1;
  pole.nlat = 72;
  tiegcm::AmieFacLatitude(pole, 1, nlev, lon0, lon0, 1, &fwind, &famie);
  EXPECT_DOUBLE_EQ(fwind(1, lon0, 1), 3.0 / 6.481e6 / 0.1);
  EXPECT_DOUBLE_EQ(fwind(2, lon0, 1), 5.0 / 6.481e6 / 0.1);
  EXPECT_DOUBLE_EQ(famie(1, lon0, 1), 6.0 / 6.481e6 / 0.1);
  EXPECT_DOUBLE_EQ(famie(2, lon0, 1), 10.0 / 6.481e6 / 0.1);
}
