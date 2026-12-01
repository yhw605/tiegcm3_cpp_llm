// Pointwise comparison of pure C++ vs Fortran reference for pdynamo `pthreed`
// (field-line vertical interpolation), plus verification of consdyn table(:,2)
// construction (C++ MagneticGrid vs Fortran build_table) and its physical
// consistency as the inverse of the ylatm forward map. Inputs are smooth
// manufactured phim2d / zpotm3d fields.
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "dynamo_integrals.h"
#include "dynamo_pthreed.h"
#include "mag_grid.h"
#include "test_data.h"

extern "C" {
void tiegcm_pthreed(int nmlat, int nmlon, int nmlev, double re, double r0,
                    const double* phim2d, const double* zpotm3d,
                    const double* ylatm, const double* dt0dts,
                    const double* dt1dts, const double* rcos0s, double* phim3d,
                    double* ed13d, double* ed23d, double* ephi3d,
                    double* elam3d, double* emz3d, double* ed1, double* ed2,
                    double* ephi, double* elam, double* table2);
}

namespace {

// consdyn constants (cm).
constexpr double kRe = 6.37122e8;
constexpr double kR0 = 6.37122e8 + 9.0e6;
constexpr double kR1 = 1.06e7;
constexpr double kAlfa = 1.668;
constexpr double kPiDyn = 3.14159265358979312;

class PthreedTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto grid = tiegcm::testing::LoadOneDayGrid();
    ASSERT_TRUE(grid.has_value()) << grid.error();
    mag_ = tiegcm::MagneticGrid::FromGrid(*grid);

    nmlat_ = mag_.nmlat;  // 97
    nmlon_ = mag_.nmlon;  // 80
    nmlonp1_ = nmlon_ + 1;
    nmlev_ = 8;

    dt0dts_.resize(nmlat_);
    dt1dts_.resize(nmlat_);
    for (int j = 0; j < nmlat_; ++j) {
      const double lat = mag_.ylatm[j];
      dt0dts_[j] = 1.0 + 0.2 * std::cos(lat);
      dt1dts_[j] = 1.0 + 0.1 * std::sin(lat);
    }

    // Smooth manufactured 2D potential (periodic: col nmlonp1 = col 1).
    const std::size_t n2 =
        static_cast<std::size_t>(nmlonp1_) * static_cast<std::size_t>(nmlat_);
    phim2d_.assign(n2, 0.0);
    for (int j = 1; j <= nmlat_; ++j) {
      const double lat = mag_.ylatm[j - 1];
      for (int i = 1; i <= nmlonp1_; ++i) {
        const double lonv = mag_.ylonm[(i - 1) % nmlon_];
        phim2d_[i2(i, j)] = 1.0e4 * std::cos(lat) * std::sin(2.0 * lonv) +
                            3.0e3 * std::sin(lat + 0.5) * std::cos(lonv);
      }
    }
    for (int j = 1; j <= nmlat_; ++j)
      phim2d_[i2(nmlonp1_, j)] = phim2d_[i2(1, j)];

    // Manufactured 3D geopotential height (cm), increasing with k (~90 km at base).
    const std::size_t n3 = n2 * static_cast<std::size_t>(nmlev_);
    zpotm3d_.assign(n3, 0.0);
    for (int j = 1; j <= nmlat_; ++j) {
      const double lat = mag_.ylatm[j - 1];
      for (int i = 1; i <= nmlonp1_; ++i) {
        const double lonv = mag_.ylonm[(i - 1) % nmlon_];
        for (int k = 1; k <= nmlev_; ++k) {
          zpotm3d_[i3(i, j, k)] = 9.0e6 + (k - 1) * 4.0e6 +
                                  2.0e5 * std::sin(lat) +
                                  1.0e5 * std::cos(lonv);
        }
      }
    }
    for (int j = 1; j <= nmlat_; ++j)
      for (int k = 1; k <= nmlev_; ++k)
        zpotm3d_[i3(nmlonp1_, j, k)] = zpotm3d_[i3(1, j, k)];
  }

  std::size_t i2(int i, int j) const {
    return static_cast<std::size_t>(j - 1) * nmlonp1_ + (i - 1);
  }
  std::size_t i3(int i, int j, int k) const {
    return (static_cast<std::size_t>(j - 1) * nmlonp1_ + (i - 1)) *
               static_cast<std::size_t>(nmlev_) +
           (k - 1);
  }

  static void Cmp(const char* name, const std::vector<double>& a,
                  const std::vector<double>& b) {
    ASSERT_EQ(a.size(), b.size()) << name << " 尺寸不符";
    double m = 0.0, amax = 0.0;
    for (std::size_t t = 0; t < a.size(); ++t) {
      ASSERT_TRUE(std::isfinite(a[t])) << name << " 非有限，idx=" << t;
      m = std::max(m, std::fabs(a[t] - b[t]) / (1.0 + std::fabs(b[t])));
      amax = std::max(amax, std::fabs(a[t]));
    }
    EXPECT_GT(amax, 0.0) << name << " 全为零，对拍无意义";
    EXPECT_LT(m, 1e-10) << name << " C++/Fortran 不一致 (MaxRelDiff=" << m
                        << ")";
  }

  tiegcm::MagneticGrid mag_;
  int nmlat_ = 0, nmlon_ = 0, nmlonp1_ = 0, nmlev_ = 0;
  std::vector<double> dt0dts_, dt1dts_, phim2d_, zpotm3d_;
};

// consdyn table(:,2): C++ MagneticGrid matches Fortran build_table pointwise,
// is monotonic, and satisfies endpoint table2[90] = pi/2.
TEST_F(PthreedTest, Table2MatchesFortranAndIsMonotonic) {
  const std::size_t n3 = static_cast<std::size_t>(nmlonp1_) *
                         static_cast<std::size_t>(nmlat_) *
                         static_cast<std::size_t>(nmlev_);
  const std::size_t n2 =
      static_cast<std::size_t>(nmlonp1_) * static_cast<std::size_t>(nmlat_);
  std::vector<double> fphim3d(n3), fed13d(n3), fed23d(n3), fephi3d(n3),
      felam3d(n3), femz3d(n3), fed1(n2), fed2(n2), fephi(n2), felam(n2);
  std::vector<double> ftable2(91);
  tiegcm_pthreed(nmlat_, nmlon_, nmlev_, kRe, kR0, phim2d_.data(),
                 zpotm3d_.data(), mag_.ylatm.data(), dt0dts_.data(),
                 dt1dts_.data(), mag_.rcos0s.data(), fphim3d.data(),
                 fed13d.data(), fed23d.data(), fephi3d.data(), felam3d.data(),
                 femz3d.data(), fed1.data(), fed2.data(), fephi.data(),
                 felam.data(), ftable2.data());

  ASSERT_EQ(mag_.table2.size(), 91u);
  Cmp("table2", mag_.table2, ftable2);
  EXPECT_DOUBLE_EQ(mag_.table2[0], 0.0);
  EXPECT_NEAR(mag_.table2[90], kPiDyn / 2.0, 1e-12);
  for (int i = 1; i <= 89; ++i) EXPECT_GT(mag_.table2[i], mag_.table2[i - 1]);
}

// table(:,2) inverts the ylatm forward map (theta0 -> lam_s):
// forward(table2[i]) approx (i-1)*dtheta.
TEST_F(PthreedTest, Table2InvertsForwardLatitudeMap) {
  const double dtheta = (4.0 * std::atan(1.0)) / (2.0 * 90.0);
  auto forward = [](double x) {
    const double tanth0 = std::fabs(std::tan(x));
    const double t0sq = tanth0 * tanth0;
    const double hamh0 =
        kR1 * tanth0 +
        kR0 * std::pow(tanth0, 2.0 + 2.0 * kAlfa) / std::pow(1.0 + t0sq, kAlfa);
    return std::atan(std::sqrt(hamh0 / kR0));
  };
  double worst = 0.0;
  for (int i = 1; i <= 89; ++i) {                           // Fortran i=2..90
    const double target = static_cast<double>(i) * dtheta;  // (i+1-1)*dtheta
    worst = std::max(worst, std::fabs(forward(mag_.table2[i]) - target));
  }
  EXPECT_LT(worst, 1e-9) << "table2 不是正向映射的逆，worst=" << worst;
}

// Full pthreed chain: C++ DynamoPthreed vs Fortran tiegcm_pthreed (6 3D + 4 2D fields).
TEST_F(PthreedTest, MatchesFortran) {
  tiegcm::PthreedInput in;
  in.nmlat = nmlat_;
  in.nmlon = nmlon_;
  in.nmlev = nmlev_;
  in.re = kRe;
  in.r0 = kR0;
  in.phim2d = phim2d_;
  in.zpotm3d = zpotm3d_;
  in.ylatm = mag_.ylatm;
  in.dt0dts = dt0dts_;
  in.dt1dts = dt1dts_;
  in.rcos0s = mag_.rcos0s;
  in.table2 = mag_.table2;
  auto res = tiegcm::DynamoPthreed(in);
  ASSERT_TRUE(res.has_value()) << res.error();

  const std::size_t n3 = static_cast<std::size_t>(nmlonp1_) *
                         static_cast<std::size_t>(nmlat_) *
                         static_cast<std::size_t>(nmlev_);
  const std::size_t n2 =
      static_cast<std::size_t>(nmlonp1_) * static_cast<std::size_t>(nmlat_);
  std::vector<double> fphim3d(n3), fed13d(n3), fed23d(n3), fephi3d(n3),
      felam3d(n3), femz3d(n3), fed1(n2), fed2(n2), fephi(n2), felam(n2);
  std::vector<double> ftable2(91);
  tiegcm_pthreed(nmlat_, nmlon_, nmlev_, kRe, kR0, phim2d_.data(),
                 zpotm3d_.data(), mag_.ylatm.data(), dt0dts_.data(),
                 dt1dts_.data(), mag_.rcos0s.data(), fphim3d.data(),
                 fed13d.data(), fed23d.data(), fephi3d.data(), felam3d.data(),
                 femz3d.data(), fed1.data(), fed2.data(), fephi.data(),
                 felam.data(), ftable2.data());

  Cmp("phim3d", res->phim3d, fphim3d);
  Cmp("ed13d", res->ed13d, fed13d);
  Cmp("ed23d", res->ed23d, fed23d);
  Cmp("ephi3d", res->ephi3d, fephi3d);
  Cmp("elam3d", res->elam3d, felam3d);
  Cmp("emz3d", res->emz3d, femz3d);
  Cmp("ed1", res->ed1, fed1);
  Cmp("ed2", res->ed2, fed2);
  Cmp("ephi", res->ephi, fephi);
  Cmp("elam", res->elam, felam);
}

// Structural invariants: 3D fields are periodic in longitude (col nmlonp1 == col 1);
// polar phim3d is constant and finite.
TEST_F(PthreedTest, OutputIsPeriodicAndPolarConstant) {
  tiegcm::PthreedInput in;
  in.nmlat = nmlat_;
  in.nmlon = nmlon_;
  in.nmlev = nmlev_;
  in.re = kRe;
  in.r0 = kR0;
  in.phim2d = phim2d_;
  in.zpotm3d = zpotm3d_;
  in.ylatm = mag_.ylatm;
  in.dt0dts = dt0dts_;
  in.dt1dts = dt1dts_;
  in.rcos0s = mag_.rcos0s;
  in.table2 = mag_.table2;
  auto res = tiegcm::DynamoPthreed(in);
  ASSERT_TRUE(res.has_value()) << res.error();

  for (int j = 1; j <= nmlat_; ++j)
    for (int k = 1; k <= nmlev_; ++k) {
      EXPECT_DOUBLE_EQ(res->phim3d[i3(nmlonp1_, j, k)],
                       res->phim3d[i3(1, j, k)]);
      EXPECT_DOUBLE_EQ(res->ephi3d[i3(nmlonp1_, j, k)],
                       res->ephi3d[i3(1, j, k)]);
    }
  // Polar rows of phim3d are constant (zonal mean) and finite.
  const double ps = res->phim3d[i3(1, 1, 1)];
  const double pn = res->phim3d[i3(1, nmlat_, 1)];
  for (int i = 1; i <= nmlonp1_; ++i)
    for (int k = 1; k <= nmlev_; ++k) {
      EXPECT_DOUBLE_EQ(res->phim3d[i3(i, 1, k)], ps);
      EXPECT_DOUBLE_EQ(res->phim3d[i3(i, nmlat_, k)], pn);
    }
  for (const double v : res->phim3d) ASSERT_TRUE(std::isfinite(v));
  for (const double v : res->elam3d) ASSERT_TRUE(std::isfinite(v));
}

// Regression guard for magnetic-latitude banding. `DynamoPthreedDistributed`
// restricts both interior and finish (poles/emz3d/periodic col) passes to each
// rank's band and stitches only `phim3d`, which relies on each cell reading only
// same-column zpot and same-row 2D fields -- here we run with 2/3/4/16 bands,
// stitch them, and compare **bit-for-bit** (bit-pattern equality, not a
// tolerance) against the whole-domain run. Bands come from the shared
// `DynamoMagBandFor`, where size=16 leaves empty bands so the empty-band branch
// is exercised too.
TEST_F(PthreedTest, BandsStitchIntoTheWholeDomainBitForBit) {
  tiegcm::PthreedInput in;
  in.nmlat = nmlat_;
  in.nmlon = nmlon_;
  in.nmlev = nmlev_;
  in.re = kRe;
  in.r0 = kR0;
  in.phim2d = phim2d_;
  in.zpotm3d = zpotm3d_;
  in.ylatm = mag_.ylatm;
  in.dt0dts = dt0dts_;
  in.dt1dts = dt1dts_;
  in.rcos0s = mag_.rcos0s;
  in.table2 = mag_.table2;
  auto whole = tiegcm::DynamoPthreed(in);
  ASSERT_TRUE(whole.has_value()) << whole.error();

  const std::size_t n3 = static_cast<std::size_t>(nmlonp1_) *
                         static_cast<std::size_t>(nmlat_) *
                         static_cast<std::size_t>(nmlev_);
  auto same_bits = [](const char* name, const std::vector<double>& a,
                      const std::vector<double>& b) {
    ASSERT_EQ(a.size(), b.size()) << name;
    int bad = 0;
    std::size_t first = 0;
    for (std::size_t t = 0; t < a.size(); ++t) {
      if (std::bit_cast<std::uint64_t>(a[t]) !=
          std::bit_cast<std::uint64_t>(b[t])) {
        if (bad == 0) first = t;
        ++bad;
      }
    }
    EXPECT_EQ(bad, 0) << name << ": 逐位不同的格子 " << bad
                      << " 个，首个在 t=" << first;
  };

  for (const int size : {2, 3, 4, 16}) {
    tiegcm::PthreedOutput st;
    for (auto* v : {&st.phim3d, &st.ed13d, &st.ed23d, &st.ephi3d, &st.elam3d,
                    &st.emz3d}) {
      v->assign(n3, 0.0);
    }
    // 2D electric fields come from step 1, held globally on each rank (band-independent).
    st.ed1 = whole->ed1;
    st.ed2 = whole->ed2;
    st.ephi = whole->ephi;
    st.elam = whole->elam;
    for (int r = 0; r < size; ++r) {
      const tiegcm::DynamoMagBand band =
          tiegcm::DynamoMagBandFor(size, r, nmlat_);
      tiegcm::PthreedInterior(in, band.j_first, band.j_last, &st);
      tiegcm::PthreedFinish(in, &st, band.j_first, band.j_last);
    }
    same_bits("phim3d", st.phim3d, whole->phim3d);
    same_bits("ed13d", st.ed13d, whole->ed13d);
    same_bits("ed23d", st.ed23d, whole->ed23d);
    same_bits("ephi3d", st.ephi3d, whole->ephi3d);
    same_bits("elam3d", st.elam3d, whole->elam3d);
    same_bits("emz3d", st.emz3d, whole->emz3d);
  }
}

}  // namespace
