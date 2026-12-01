// Point-by-point comparison between pure C++ and Fortran reference for the
// pdynamo electric-field differentiation kernels (pthreed 2D / pefield 3D).
// Inputs are manufactured smooth potentials phim2d/phim3d (periodic with
// col nmlonp1 == col 1), positive manufactured dt0dts/dt1dts, and true
// consdyn rcos0s from the one-day test magnetic grid.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "dynamo_efield.h"
#include "mag_grid.h"
#include "test_data.h"

extern "C" {
void tiegcm_efield2d(int nmlat, int nmlon, double r0, const double* phim2d,
                     const double* dt0dts, const double* dt1dts,
                     const double* rcos0s, double* ed1, double* ed2,
                     double* ephi, double* elam);
void tiegcm_efield3d(int nmlat, int nmlon, int nmlev, const double* phim3d,
                     const double* dt0dts, const double* rcos0s,
                     double* ephi3d, double* elam3d, double* emz3d);
}

namespace {

class EFieldTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto grid = tiegcm::testing::LoadOneDayGrid();
    ASSERT_TRUE(grid.has_value()) << grid.error();
    mag_ = tiegcm::MagneticGrid::FromGrid(*grid);

    nmlat_ = mag_.nmlat;   // 97
    nmlon_ = mag_.nmlon;   // 80
    nmlonp1_ = nmlon_ + 1;
    nmlev_ = 8;
    r0_ = 6371.0 + 90.0;   // h0 = 90 km
    rcos0s_ = mag_.rcos0s;  // true consdyn rcos0s

    // dt0dts / dt1dts: manufactured positive values (denominator must not be zero).
    dt0dts_.resize(nmlat_);
    dt1dts_.resize(nmlat_);
    for (int j = 0; j < nmlat_; ++j) {
      const double lat = mag_.ylatm[j];
      dt0dts_[j] = 1.0 + 0.2 * std::cos(lat);
      dt1dts_[j] = 1.0 + 0.1 * std::sin(lat);
    }

    // Manufactured smooth 2D potential (row-major, periodic col nmlonp1 = col 1).
    const std::size_t n2 =
        static_cast<std::size_t>(nmlonp1_) * static_cast<std::size_t>(nmlat_);
    phim2d_.assign(n2, 0.0);
    for (int j = 1; j <= nmlat_; ++j) {
      const double lat = mag_.ylatm[j - 1];
      for (int i = 1; i <= nmlonp1_; ++i) {
        const double lonv = mag_.ylonm[(i - 1) % nmlon_];
        phim2d_[i2(i, j)] =
            1.0e4 * std::cos(lat) * std::sin(2.0 * lonv) +
            3.0e3 * std::sin(lat + 0.5) * std::cos(lonv);
      }
    }
    for (int j = 1; j <= nmlat_; ++j) phim2d_[i2(nmlonp1_, j)] = phim2d_[i2(1, j)];

    // Manufactured smooth 3D potential (row-major, periodic col nmlonp1 = col 1).
    const std::size_t n3 = n2 * static_cast<std::size_t>(nmlev_);
    phim3d_.assign(n3, 0.0);
    for (int j = 1; j <= nmlat_; ++j) {
      const double lat = mag_.ylatm[j - 1];
      for (int i = 1; i <= nmlonp1_; ++i) {
        const double lonv = mag_.ylonm[(i - 1) % nmlon_];
        for (int k = 1; k <= nmlev_; ++k) {
          phim3d_[i3(i, j, k)] =
              1.0e4 * std::cos(lat) * std::sin(2.0 * lonv) +
              3.0e3 * std::sin(lat + 0.5) * std::cos(lonv) +
              200.0 * (k - 1) * std::cos(lat);
        }
      }
    }
    for (int j = 1; j <= nmlat_; ++j)
      for (int k = 1; k <= nmlev_; ++k)
        phim3d_[i3(nmlonp1_, j, k)] = phim3d_[i3(1, j, k)];
  }

  std::size_t i2(int i, int j) const {
    return static_cast<std::size_t>(j - 1) * nmlonp1_ + (i - 1);
  }
  std::size_t i3(int i, int j, int k) const {
    return (static_cast<std::size_t>(j - 1) * nmlonp1_ + (i - 1)) *
               static_cast<std::size_t>(nmlev_) + (k - 1);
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
    EXPECT_LT(m, 1e-10) << name << " C++/Fortran 不一致 (MaxRelDiff=" << m << ")";
  }

  tiegcm::MagneticGrid mag_;
  int nmlat_ = 0, nmlon_ = 0, nmlonp1_ = 0, nmlev_ = 0;
  double r0_ = 0.0;
  std::vector<double> rcos0s_, dt0dts_, dt1dts_, phim2d_, phim3d_;
};

TEST_F(EFieldTest, EField2DMatchesFortran) {
  tiegcm::EField2DInput in;
  in.nmlat = nmlat_;
  in.nmlon = nmlon_;
  in.r0 = r0_;
  in.phim2d = phim2d_;
  in.dt0dts = dt0dts_;
  in.dt1dts = dt1dts_;
  in.rcos0s = rcos0s_;
  auto res = tiegcm::DynamoEField2D(in);
  ASSERT_TRUE(res.has_value()) << res.error();

  const std::size_t n2 =
      static_cast<std::size_t>(nmlonp1_) * static_cast<std::size_t>(nmlat_);
  std::vector<double> fed1(n2), fed2(n2), fephi(n2), felam(n2);
  tiegcm_efield2d(nmlat_, nmlon_, r0_, phim2d_.data(), dt0dts_.data(),
                  dt1dts_.data(), rcos0s_.data(), fed1.data(), fed2.data(),
                  fephi.data(), felam.data());

  Cmp("ed1", res->ed1, fed1);
  Cmp("ed2", res->ed2, fed2);
  Cmp("ephi", res->ephi, fephi);
  Cmp("elam", res->elam, felam);
}

TEST_F(EFieldTest, EField3DMatchesFortran) {
  tiegcm::EField3DInput in;
  in.nmlat = nmlat_;
  in.nmlon = nmlon_;
  in.nmlev = nmlev_;
  in.phim3d = phim3d_;
  in.dt0dts = dt0dts_;
  in.rcos0s = rcos0s_;
  auto res = tiegcm::DynamoEField3D(in);
  ASSERT_TRUE(res.has_value()) << res.error();

  const std::size_t n3 = static_cast<std::size_t>(nmlonp1_) *
                         static_cast<std::size_t>(nmlat_) *
                         static_cast<std::size_t>(nmlev_);
  std::vector<double> fephi(n3), felam(n3), femz(n3);
  tiegcm_efield3d(nmlat_, nmlon_, nmlev_, phim3d_.data(), dt0dts_.data(),
                  rcos0s_.data(), fephi.data(), felam.data(), femz.data());

  Cmp("ephi3d", res->ephi3d, fephi);
  Cmp("elam3d", res->elam3d, felam);
  Cmp("emz3d", res->emz3d, femz);
}

// Structural invariant: 2D/3D electric fields are periodic in longitude (col nmlonp1 == col 1) and nontrivial.
TEST_F(EFieldTest, OutputIsLongitudePeriodic) {
  tiegcm::EField2DInput in2;
  in2.nmlat = nmlat_;
  in2.nmlon = nmlon_;
  in2.r0 = r0_;
  in2.phim2d = phim2d_;
  in2.dt0dts = dt0dts_;
  in2.dt1dts = dt1dts_;
  in2.rcos0s = rcos0s_;
  auto r2 = tiegcm::DynamoEField2D(in2);
  ASSERT_TRUE(r2.has_value()) << r2.error();
  for (int j = 2; j <= nmlat_ - 1; ++j) {
    EXPECT_DOUBLE_EQ(r2->ed1[i2(nmlonp1_, j)], r2->ed1[i2(1, j)]);
    EXPECT_DOUBLE_EQ(r2->ephi[i2(nmlonp1_, j)], r2->ephi[i2(1, j)]);
  }

  tiegcm::EField3DInput in3;
  in3.nmlat = nmlat_;
  in3.nmlon = nmlon_;
  in3.nmlev = nmlev_;
  in3.phim3d = phim3d_;
  in3.dt0dts = dt0dts_;
  in3.rcos0s = rcos0s_;
  auto r3 = tiegcm::DynamoEField3D(in3);
  ASSERT_TRUE(r3.has_value()) << r3.error();
  for (int j = 2; j <= nmlat_ - 1; ++j)
    for (int k = 1; k <= nmlev_; ++k) {
      EXPECT_DOUBLE_EQ(r3->ephi3d[i3(nmlonp1_, j, k)], r3->ephi3d[i3(1, j, k)]);
      EXPECT_DOUBLE_EQ(r3->elam3d[i3(nmlonp1_, j, k)], r3->elam3d[i3(1, j, k)]);
    }
}

}  // namespace
