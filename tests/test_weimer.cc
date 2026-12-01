// Cross-validation: pure C++ Weimer 2005 port (WeimerModel) vs Fortran
// reference backend (WeimerFortranBackend -> wei05sc_ref.F90). Both consume
// the exact same raw coefficient bytes and compare bndyfitr / potential /
// field-aligned current factor / dipole tilt / day-of-year conversion point by
// point. Depends on external coefficient file; whole suite skipped if missing.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <string>
#include <vector>

#include "grid.h"
#include "heelis.h"
#include "high_lat_potential.h"
#include "mag_grid.h"
#include "test_data.h"
#include "weimer.h"
#include "weimer_fortran_backend.h"

namespace {

using tiegcm::testing::kRtd;
using tiegcm::testing::WeimerCoeffsPath;

constexpr double kRelTol = 1e-6;    // Relative error upper bound
constexpr double kAbsFloor = 1e-9;  // Absolute error floor (avoids relative error blow-up near 0)

struct ImfCase {
  double angle, bt, tilt, swvel, swden;
};

// Load coefficients; skip calling tests via GTEST_SKIP if missing or failed.
class WeimerTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const std::string path = WeimerCoeffsPath();
    if (!std::filesystem::exists(path)) {
      GTEST_SKIP() << "缺少 Weimer 系数文件 " << path;
    }
    auto coeffs = tiegcm::LoadWeimerCoeffs(path);
    ASSERT_TRUE(coeffs.has_value()) << coeffs.error();
    cpp = std::make_unique<tiegcm::WeimerModel>(*coeffs);
    fb = std::make_unique<tiegcm::WeimerFortranBackend>(*coeffs);
  }

  std::string path_ = WeimerCoeffsPath();
  std::unique_ptr<tiegcm::WeimerModel> cpp;
  std::unique_ptr<tiegcm::WeimerFortranBackend> fb;
};

// Compare both backends on a scalar field (epot or mpfac) over (lat, mlt) points.
// Returns max relative error and reports the point of max absolute error for diagnostics.
template <typename Fn1, typename Fn2>
double MaxRelDiff(Fn1 cpp_fn, Fn2 for_fn, double* worst_abs, double* wlat,
                  double* wmlt) {
  double maxrel = 0, maxabs = 0, blat = 0, bmlt = 0;
  for (double lat = -90.0; lat <= 90.0001; lat += 5.0) {
    for (double mlt = 0.0; mlt < 24.0; mlt += 1.0) {
      const double a = cpp_fn(lat, mlt);
      const double b = for_fn(lat, mlt);
      const double absdiff = std::fabs(a - b);
      const double denom = std::max(std::fabs(a), std::fabs(b));
      const double rel = denom > kAbsFloor ? absdiff / denom : absdiff;
      maxrel = std::max(maxrel, rel);
      if (absdiff > maxabs) {
        maxabs = absdiff;
        blat = lat;
        bmlt = mlt;
      }
    }
  }
  *worst_abs = maxabs;
  *wlat = blat;
  *wmlt = bmlt;
  return maxrel;
}

// Dipole tilt: across years, seasons, and UT.
TEST_F(WeimerTest, DipoleTiltMatchesFortran) {
  const double dates[][4] = {{2002, 3, 22, 0.0},
                             {2002, 6, 21, 12.5},
                             {2002, 12, 21, 18.0},
                             {1998, 9, 23, 6.25}};
  for (const auto& d : dates) {
    const int iyr = static_cast<int>(d[0]), imo = static_cast<int>(d[1]),
              ida = static_cast<int>(d[2]);
    const double tc = tiegcm::WeimerModel::DipoleTiltDeg(iyr, imo, ida, d[3]);
    const double tf =
        tiegcm::WeimerFortranBackend::DipoleTiltDeg(iyr, imo, ida, d[3]);
    EXPECT_NEAR(tc, tf, 1e-9 * std::max(1.0, std::fabs(tf)))
        << "dipole tilt 不一致 " << iyr << "/" << imo << "/" << ida
        << " ut=" << d[3];
  }
}

// Day of year -> month/day (including leap year).
TEST_F(WeimerTest, Cvt2mdMatchesFortran) {
  for (int yr : {2001, 2004}) {
    for (int nda = 1; nda <= 365; nda += 37) {
      int mc = -1, dc = -1, mf = -1, df = -1;
      tiegcm::WeimerModel::Cvt2md(yr, nda, &mc, &dc);
      tiegcm::WeimerFortranBackend::Cvt2md(yr, nda, &mf, &df);
      EXPECT_EQ(mc, mf) << "cvt2md 月不符 yr=" << yr << " nda=" << nda;
      EXPECT_EQ(dc, df) << "cvt2md 日不符 yr=" << yr << " nda=" << nda;
    }
  }
}

TEST_F(WeimerTest, BndyfitrMatchesFortranAcrossImfCases) {
  const std::vector<ImfCase> cases = {{0.0, 5.0, 0.0, 400.0, 5.0},
                                      {90.0, 8.0, 23.4, 500.0, 8.0},
                                      {180.0, 3.0, -15.0, 350.0, 3.0},
                                      {270.0, 10.0, 30.0, 600.0, 10.0}};
  for (const auto& c : cases) {
    cpp->SetModel(c.angle, c.bt, c.tilt, c.swvel, c.swden,
                  tiegcm::WeimerQuantity::kEpot);
    fb->SetModel(c.angle, c.bt, c.tilt, c.swvel, c.swden,
                 tiegcm::WeimerQuantity::kEpot);
    EXPECT_NEAR(cpp->bndyfitr(), fb->bndyfitr(),
                1e-10 * std::max(1.0, std::fabs(fb->bndyfitr())))
        << "bndyfitr 不一致 @angle=" << c.angle;
  }
}

TEST_F(WeimerTest, EpotMatchesFortranAcrossImfCases) {
  const std::vector<ImfCase> cases = {{0.0, 5.0, 0.0, 400.0, 5.0},
                                      {90.0, 8.0, 23.4, 500.0, 8.0},
                                      {180.0, 3.0, -15.0, 350.0, 3.0},
                                      {270.0, 10.0, 30.0, 600.0, 10.0}};
  for (const auto& c : cases) {
    cpp->SetModel(c.angle, c.bt, c.tilt, c.swvel, c.swden,
                  tiegcm::WeimerQuantity::kEpot);
    fb->SetModel(c.angle, c.bt, c.tilt, c.swvel, c.swden,
                 tiegcm::WeimerQuantity::kEpot);
    double wabs, wlat, wmlt;
    const double rel =
        MaxRelDiff([&](double la, double ml) { return cpp->EpotValue(la, ml); },
                   [&](double la, double ml) { return fb->EpotValue(la, ml); },
                   &wabs, &wlat, &wmlt);
    EXPECT_LT(rel, kRelTol) << std::format(
        "epot 相对误差超限 {:.3e} @lat={:.1f},mlt={:.1f} abs={:.3e}", rel, wlat,
        wmlt, wabs);
  }
}

TEST_F(WeimerTest, MpFacMatchesFortranAcrossImfCases) {
  const std::vector<ImfCase> cases = {{0.0, 5.0, 0.0, 400.0, 5.0},
                                      {90.0, 8.0, 23.4, 500.0, 8.0},
                                      {180.0, 3.0, -15.0, 350.0, 3.0},
                                      {270.0, 10.0, 30.0, 600.0, 10.0}};
  for (const auto& c : cases) {
    cpp->SetModel(c.angle, c.bt, c.tilt, c.swvel, c.swden,
                  tiegcm::WeimerQuantity::kBpot);
    fb->SetModel(c.angle, c.bt, c.tilt, c.swvel, c.swden,
                 tiegcm::WeimerQuantity::kBpot);
    double wabs, wlat, wmlt;
    const double rel =
        MaxRelDiff([&](double la, double ml) { return cpp->MpFac(la, ml); },
                   [&](double la, double ml) { return fb->MpFac(la, ml); },
                   &wabs, &wlat, &wmlt);
    EXPECT_LT(rel, kRelTol) << std::format(
        "mpfac 相对误差超限 {:.3e} @lat={:.1f},mlt={:.1f} abs={:.3e}", rel,
        wlat, wmlt, wabs);
  }
}

// Orchestration check: phihm / ctpoten assembled on the full magnetic grid by
// C++ WeimerPotentialModel (via HighLatPotential) match the Fortran reference
// orchestrated per point and hemisphere following weimer05.
TEST_F(WeimerTest, HighLatPotentialOrchestrationMatchesFortran) {
  const tiegcm::Grid grid = *tiegcm::testing::LoadOneDayGrid();
  const tiegcm::MagneticGrid mg = tiegcm::MagneticGrid::FromGrid(grid);
  const int nmlon = mg.nmlon, nmlat = mg.nmlat;
  const std::size_t nmlonp1 = static_cast<std::size_t>(nmlon + 1);
  const int nmlat0 = (nmlat + 1) / 2;

  // Solar dipole longitude (rad). Shared by both orchestrations, so a representative constant suffices.
  const double sunlon_rad = -106.4 / kRtd;

  tiegcm::HighLatInput in;
  in.iyear = 2002;
  in.iday = 81;
  in.ut_hr = 6.0;
  in.by_imf = 5.0;
  in.bz_imf = -8.0;
  in.swvel = 500.0;
  in.swden = 8.0;
  in.power = 18.0;

  // --- Reference: Fortran backend, orchestrated per point and hemisphere per weimer05 ---
  double by = in.by_imf, bz = in.bz_imf;
  if (by == 0.0 && bz == 0.0) bz = 0.01;
  const double bt = std::sqrt(by * by + bz * bz);
  const double angl = std::atan2(by, bz) * kRtd;
  int imo = 0, ida = 0;
  tiegcm::WeimerFortranBackend::Cvt2md(in.iyear, in.iday, &imo, &ida);
  const double tilt =
      tiegcm::WeimerFortranBackend::DipoleTiltDeg(in.iyear, imo, ida, in.ut_hr);

  std::vector<double> ref(nmlonp1 * static_cast<std::size_t>(nmlat), 0.0);
  double weictpoten[2] = {0.0, 0.0};
  double crad_deg[2] = {0.0, 0.0};
  for (int ih = 0; ih < 2; ++ih) {
    const double hem = (ih == 0) ? -1.0 : 1.0;
    fb->SetModel(hem * angl, bt, hem * tilt, in.swvel, in.swden,
                 tiegcm::WeimerQuantity::kEpot);
    crad_deg[ih] = fb->bndyfitr() / 2.0;
    const int j1 = (ih == 0) ? 1 : nmlat0 + 1;
    const int j2 = (ih == 0) ? nmlat0 : nmlat;
    double vmax = 0.0, vmin = 0.0;
    for (int j = j1; j <= j2; ++j) {
      const double mlat = std::fabs(mg.ylatm[j - 1]) * kRtd;
      for (int i = 1; i <= nmlon; ++i) {
        const double rmlt = (mg.ylonm[i - 1] - sunlon_rad) * kRtd / 15.0 + 12.0;
        const double v = fb->EpotValue(mlat, rmlt) * 1000.0;
        ref[static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1)] = v;
        vmax = std::max(vmax, v);
        vmin = std::min(vmin, v);
      }
    }
    weictpoten[ih] = 0.001 * (vmax - vmin);
  }
  for (int j = 1; j <= nmlat; ++j) {
    const std::size_t base = static_cast<std::size_t>(j - 1) * nmlonp1;
    ref[base + static_cast<std::size_t>(nmlon)] = ref[base];
  }
  const double ref_ctpoten = 0.5 * (weictpoten[0] + weictpoten[1]);

  // --- System under test: C++ interface ---
  auto model = tiegcm::MakeHighLatPotential("WEIMER", path_);
  ASSERT_TRUE(model.has_value()) << model.error();
  const tiegcm::HighLatOutput out = (*model)->Compute(mg, sunlon_rad, in);

  ASSERT_EQ(out.phihm.size(), ref.size()) << "phihm 尺寸不符";
  constexpr double kAbsTol = 1e-3;  // V: sub-millivolt, well below physical significance
  double maxrel = 0.0, maxabs = 0.0;
  for (std::size_t k = 0; k < ref.size(); ++k) {
    const double absdiff = std::fabs(out.phihm[k] - ref[k]);
    const double denom = std::max(std::fabs(out.phihm[k]), std::fabs(ref[k]));
    const double rel = denom > kAbsFloor ? absdiff / denom : absdiff;
    maxrel = std::max(maxrel, rel);
    maxabs = std::max(maxabs, absdiff);
    // Pointwise: either relative or absolute tolerance satisfied.
    EXPECT_TRUE(rel < kRelTol || absdiff < kAbsTol)
        << "编排 phihm 逐点误差超限 @" << k << " rel=" << rel;
  }
  EXPECT_LT(maxabs, 1.0) << "编排 phihm 最大绝对误差 " << maxabs << " V";

  const double ctdiff = std::fabs(out.ctpoten - ref_ctpoten);
  EXPECT_TRUE(ctdiff < kRelTol * std::max(1.0, std::fabs(ref_ctpoten)) ||
              ctdiff < 1e-4)
      << "ctpoten 不一致: cpp=" << out.ctpoten << " for=" << ref_ctpoten;

  // wei05loc: theta0 = (bndyfitr/2) deg to rad, offc = 4.2°, dskofc = 0.
  ASSERT_TRUE(out.has_weimer_oval);
  const double dtr = 1.0 / kRtd;
  double byloc = in.by_imf;
  if (byloc > 7.0) byloc = 7.0;
  if (byloc < -11.0) byloc = -11.0;
  const double plevel = 2.09 * std::log(in.power);
  const double rahp = 14.20 + 0.96 * plevel;
  for (int ih = 0; ih < 2; ++ih) {
    const double hem = (ih == 0) ? -1.0 : 1.0;
    EXPECT_NEAR(out.theta0[ih], crad_deg[ih] * dtr, 1e-10);
    EXPECT_NEAR(out.offc[ih], 4.2 * dtr, 1e-15);
    EXPECT_DOUBLE_EQ(out.dskofc[ih], 0.0);
    EXPECT_NEAR(out.offa[ih], 4.2 * dtr, 1e-15);
    EXPECT_NEAR(out.dskofa[ih], -2.5 * dtr, 1e-15);
    const double rccp = -3.80 + 8.48 * std::pow(weictpoten[ih], 0.1875);
    const double racp = -0.43 + 9.69 * std::pow(weictpoten[ih], 0.1875);
    const double arad = crad_deg[ih] + (std::max(racp, rahp) - rccp);
    EXPECT_NEAR(out.rrad[ih], arad * dtr, 1e-10);
    const double mltd = 9.39 - hem * 0.21 * byloc;
    EXPECT_NEAR(out.phid[ih], (mltd - 12.0) * 15.0 * dtr, 1e-12);
  }
}

// Heelis adapter: interface output must match calling HeelisPotential directly.
TEST_F(WeimerTest, HeelisAdapterMatchesDirectKernel) {
  const tiegcm::Grid grid = *tiegcm::testing::LoadOneDayGrid();
  const tiegcm::MagneticGrid mg = tiegcm::MagneticGrid::FromGrid(grid);
  const std::size_t nmlonp1 = static_cast<std::size_t>(mg.nmlon + 1);
  const double sunlon_rad = -106.4 / kRtd;

  tiegcm::HeelisPotentialModel heelis;
  tiegcm::HighLatInput hin;
  hin.ctpoten = 30.0;
  hin.by_imf = 5.0;
  const tiegcm::HighLatOutput hout = heelis.Compute(mg, sunlon_rad, hin);

  const tiegcm::HeelisParams p =
      tiegcm::AuroraConsHeelis(hin.ctpoten, hin.by_imf, /*heelis=*/true);
  std::vector<double> direct(nmlonp1 * static_cast<std::size_t>(mg.nmlat), 0.0);
  tiegcm::HeelisPotential(p, mg.ylatm, mg.ylonm, sunlon_rad, direct);

  ASSERT_EQ(hout.phihm.size(), direct.size());
  for (std::size_t k = 0; k < direct.size(); ++k) {
    EXPECT_EQ(hout.phihm[k], direct[k])
        << "Heelis 适配器与直接内核不一致 @" << k;
  }
  EXPECT_EQ(hout.ctpoten, hin.ctpoten) << "Heelis ctpoten 应透传输入";
}

TEST(PotentialModel, Weimer01ZerosLikeTheElseBranch) {
  const tiegcm::PotentialModelKind weimer01 =
      tiegcm::ClassifyPotentialModel("weimer01");
  EXPECT_TRUE(weimer01.weimer01);
  EXPECT_TRUE(weimer01.WeimerPrefix());
  EXPECT_TRUE(weimer01.ZeroPotential());
  EXPECT_FALSE(weimer01.weimer05);
  const tiegcm::PotentialModelKind weimer =
      tiegcm::ClassifyPotentialModel("WEIMER05");
  EXPECT_TRUE(weimer.weimer05);
  EXPECT_FALSE(weimer.ZeroPotential());
  const tiegcm::PotentialModelKind amie =
      tiegcm::ClassifyPotentialModel("AMIE");
  EXPECT_TRUE(amie.amie);
  EXPECT_TRUE(amie.Known());
  EXPECT_FALSE(amie.ZeroPotential());
  EXPECT_FALSE(amie.heelis);
}

}  // namespace
