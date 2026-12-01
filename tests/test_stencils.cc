// pdynamo 系数装配（colath + stencils 链）纯 C++ 与 Fortran 参考对拍。
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <vector>

#include "dynamo_coefficients.h"
#include "mag_grid.h"
#include "test_data.h"

extern "C" {
void tiegcm_stencils_colath(const double* ylatm, const double* ylonm, int nmlat,
                            int nmlonp1, int nmlat0, const double* theta0,
                            const double* offc, const double* dskofc,
                            double sunlon, double rtd, double dtr,
                            double* pfrac);
void tiegcm_stencils_assemble(double* zigm11, double* zigm22, double* zigmc,
                              double* zigm2, const double* rhs,
                              const double* phihm, const double* pfrac,
                              int nmlonp1, int nmlat, int nmlon0, int nmlat0,
                              int nmlath, double dlatm, double dlonm, double dtr,
                              double pi_dyn, double* cofum, double* c0rhs);
}

namespace {

using tiegcm::testing::kPi;

constexpr double kPiDyn = 3.14159265358979312;

// 一天算例磁网格 + 一组固定的极光椭圆参数 / 太阳经度。
class StencilsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto grid = tiegcm::testing::LoadOneDayGrid();
    ASSERT_TRUE(grid.has_value()) << grid.error();
    mag_ = tiegcm::MagneticGrid::FromGrid(*grid);

    nmlat_ = mag_.nmlat;          // 97
    nmlon_ = mag_.nmlon;          // 80
    nmlonp1_ = nmlon_ + 1;        // 81
    nmlon0_ = nmlon_ + 1;         // 81
    nmlat0_ = (nmlat_ + 1) / 2;   // 49
    nmlath_ = (nmlat_ + 1) / 2;   // 49

    oval_.theta0_n = 0.30;
    oval_.theta0_s = 0.34;
    oval_.offc_n = 0.10;
    oval_.offc_s = 0.12;
    oval_.dskofc_n = 0.05;
    oval_.dskofc_s = 0.06;
    sunlon_ = -1.85;  // rad
  }

  // 用光滑函数填满 (nmlonp1 × nmlat) 行主序场，列 nmlonp1 = 列 1（周期）。
  std::vector<double> MakeField(double base, double a1, int k1, double a2,
                                int k2) const {
    std::vector<double> v(static_cast<std::size_t>(nmlonp1_) * nmlat_, 0.0);
    for (int jj = 1; jj <= nmlat_; ++jj) {
      const double lat = kPi * (jj - 1) / (nmlat_ - 1);  // 南极→北极
      for (int i = 1; i <= nmlonp1_; ++i) {
        const double lon = 2.0 * kPi * (i - 1) / nmlon_;
        double val = base + a1 * std::sin(k1 * lon) * std::cos(lat) +
                     a2 * std::cos(k2 * lon + lat);
        if (i == nmlonp1_) {
          val = v[static_cast<std::size_t>(jj - 1) * nmlonp1_];  // 周期列
        }
        v[static_cast<std::size_t>(jj - 1) * nmlonp1_ + (i - 1)] = val;
      }
    }
    return v;
  }

  tiegcm::MagneticGrid mag_;
  int nmlat_, nmlon_, nmlonp1_, nmlon0_, nmlat0_, nmlath_;
  tiegcm::AuroralOvalParams oval_;
  double sunlon_ = 0.0;
};

// 所有元素的最大相对差（带 1.0 绝对底），要求 < 1e-10。
double MaxRelDiff(const std::vector<double>& a, const std::vector<double>& b) {
  double m = 0.0;
  for (std::size_t k = 0; k < a.size(); ++k) {
    m = std::max(m, std::fabs(a[k] - b[k]) / (1.0 + std::fabs(b[k])));
  }
  return m;
}

TEST_F(StencilsTest, ColathMatchesFortran) {
  const tiegcm::AuroralOvalParams& o = oval_;
  const std::vector<double> cpp = tiegcm::Colath(mag_, sunlon_, o);
  ASSERT_EQ(cpp.size(),
            static_cast<std::size_t>(nmlonp1_) * static_cast<std::size_t>(nmlat0_));

  std::vector<double> fortran(cpp.size(), 0.0);
  const double theta0[2] = {o.theta0_n, o.theta0_s};
  const double offc[2] = {o.offc_n, o.offc_s};
  const double dskofc[2] = {o.dskofc_n, o.dskofc_s};
  const double rtd = 180.0 / kPi;
  const double dtr = kPi / 180.0;
  tiegcm_stencils_colath(mag_.ylatm.data(), mag_.ylonm.data(), nmlat_, nmlonp1_,
                         nmlat0_, theta0, offc, dskofc, sunlon_, rtd, dtr,
                         fortran.data());

  // pfrac 应覆盖 [0,1] 全谱（低纬=1、高纬=0、过渡带内部）。
  double pmin = 1e9, pmax = -1e9;
  for (const double p : cpp) {
    ASSERT_TRUE(std::isfinite(p));
    ASSERT_GE(p, 0.0);
    ASSERT_LE(p, 1.0);
    pmin = std::min(pmin, p);
    pmax = std::max(pmax, p);
  }
  EXPECT_NEAR(pmin, 0.0, 1e-12);
  EXPECT_NEAR(pmax, 1.0, 1e-12);

  EXPECT_LT(MaxRelDiff(cpp, fortran), 1e-12) << "colath C++/Fortran 不一致";
}

TEST_F(StencilsTest, AssembleMatchesFortran) {
  tiegcm::DynamoCoeffInput in;
  in.zigm11_glb = MakeField(1.0, 0.30, 2, 0.20, 1);
  in.zigm22_glb = MakeField(1.5, 0.25, 3, 0.15, 2);
  in.zigmc_glb = MakeField(0.5, 0.20, 1, 0.10, 3);
  in.zigm2_glb = MakeField(0.4, 0.15, 2, 0.12, 1);
  in.rhs_glb = MakeField(0.0, 1.0e-6, 1, 5.0e-7, 2);
  in.phihm = MakeField(0.0, 1.0e4, 1, 5.0e3, 2);

  auto res = tiegcm::AssembleDynamoCoefficients(mag_, in, sunlon_, oval_);
  ASSERT_TRUE(res.has_value()) << res.error();
  const tiegcm::DynamoCoeffOutput& out = *res;
  ASSERT_EQ(out.nmlon0, nmlon0_);
  ASSERT_EQ(out.nmlat0, nmlat0_);

  const std::size_t ncoef =
      static_cast<std::size_t>(nmlon0_) * static_cast<std::size_t>(nmlat0_) * 9;
  const std::size_t nrhs =
      static_cast<std::size_t>(nmlon0_) * static_cast<std::size_t>(nmlat0_);
  ASSERT_EQ(out.cofum.size(), ncoef);
  ASSERT_EQ(out.c0rhs.size(), nrhs);

  // Fortran 参考：pfrac 用 C++ Colath 的输出（两版已验证一致），保证装配同源。
  const std::vector<double> pfrac = tiegcm::Colath(mag_, sunlon_, oval_);

  std::vector<double> z11 = in.zigm11_glb;
  std::vector<double> z22 = in.zigm22_glb;
  std::vector<double> zc = in.zigmc_glb;
  std::vector<double> z2 = in.zigm2_glb;
  std::vector<double> fcofum(ncoef, 0.0);
  std::vector<double> fc0rhs(nrhs, 0.0);
  const double dlatm = kPiDyn / (nmlat_ - 1);
  const double dlonm = 2.0 * kPiDyn / nmlon_;
  const double dtr = kPi / 180.0;
  tiegcm_stencils_assemble(z11.data(), z22.data(), zc.data(), z2.data(),
                           in.rhs_glb.data(), in.phihm.data(), pfrac.data(),
                           nmlonp1_, nmlat_, nmlon0_, nmlat0_, nmlath_, dlatm,
                           dlonm, dtr, kPiDyn, fcofum.data(), fc0rhs.data());

  // 系数不应全为零（否则对拍无意义）。
  double cmax = 0.0;
  for (const double v : out.cofum) cmax = std::max(cmax, std::fabs(v));
  EXPECT_GT(cmax, 0.0);

  EXPECT_LT(MaxRelDiff(out.cofum, fcofum), 1e-10) << "cofum C++/Fortran 不一致";
  EXPECT_LT(MaxRelDiff(out.c0rhs, fc0rhs), 1e-10) << "c0rhs C++/Fortran 不一致";
}

}  // namespace
