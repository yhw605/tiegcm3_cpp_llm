// pdynamo `pthreed`（场线垂直插值）纯 C++ 与 Fortran 参考逐点对拍，并验证
// consdyn table(:,2) 的构建（C++ MagneticGrid vs Fortran build_table）与其
// 作为 ylatm 正向映射逆的物理一致性。输入为制造的光滑 phim2d / zpotm3d。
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

// consdyn 常数（cm）。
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

    // 制造光滑 2D 电位（列 nmlonp1 = 列 1 周期）。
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

    // 制造 3D 位势高度（cm），随 k 递增（底层 ~90 km）。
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

// consdyn table(:,2)：C++ MagneticGrid 与 Fortran build_table 逐点一致，且
// 单调、端点 table2[90]=π/2。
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

// table(:,2) 是 ylatm 正向映射（θ0→λs）的逆：forward(table2[i]) ≈ (i-1)·dtheta。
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

// pthreed 全链：C++ DynamoPthreed vs Fortran tiegcm_pthreed（6 个 3D 场 + 4 个 2D 场）。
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

// 结构不变量：3D 场经度周期（列 nmlonp1 == 列 1）、极点 phim3d 为常数、有限。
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
  // 极行 phim3d 为常数（经向均值），且有限。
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

// 按磁纬切开的护网。`DynamoPthreedDistributed` 现在把 interior 与收尾（极点/emz3d/
// 周期列）两段都限制在本带，然后只把 `phim3d` 拼回，所以它成立的前提是「每个格子只读
// 同列的 zpot 与同行的二维量」——这里按 2/3/4/16 条带各跑一遍再拼，与整域一遍**逐位**
// 比（位模式比较，不是容差；20 号 §6.83）。带划分用的是链上共用的 `DynamoMagBandFor`，
// 其中 size=16 会留出空带，正好把空带的分支也走一遍。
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
    // 2D 电场来自第 1 段，每个 rank 整域持有，与带无关。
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
