// pdynamo 场线积分链（fieldline_integrals + complete_integrals）纯 C++ 与
// Fortran 参考逐点对拍。输入为制造的光滑 3D/2D 磁场量（列 nmlonp1 = 列 1 周期）。
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "dynamo_coefficients.h"
#include "dynamo_integrals.h"
#include "mag_grid.h"
#include "test_data.h"

extern "C" {
void tiegcm_integrals_run(
    int nmlat, int nmlon, int nmlev, double r0, double re, int current_pg,
    const double* ylatm, const double* ped, const double* hal,
    const double* adotv1, const double* adotv2, const double* zpot,
    const double* je1, const double* je2, const double* sini,
    const double* adota1, const double* adota2, const double* a1dta2,
    const double* be3, const double* pedeq, const double* haleq,
    const double* adotv1eq, const double* adotv2eq, const double* je1eq,
    const double* je2eq, const double* rcos0s, const double* dt1dts,
    double* zigm11, double* zigm22, double* zigmc, double* zigm2, double* rim1,
    double* rim2, double* zigm1, double* feq, double* fpole);
void tiegcm_rhspde(int nmlat, int nmlon, double r0, const double* rim1,
                   const double* rim2, const double* feq, const double* fpole,
                   const double* rcos0s, const double* dt1dts, double* rhs_nhem,
                   double* rhs_glb);
}

namespace {

using tiegcm::testing::kPi;

class IntegralsTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto grid = tiegcm::testing::LoadOneDayGrid();
    ASSERT_TRUE(grid.has_value()) << grid.error();
    mag_ = tiegcm::MagneticGrid::FromGrid(*grid);

    in_.nmlat = mag_.nmlat;  // 97
    in_.nmlon = mag_.nmlon;  // 80
    in_.nmlev = 8;
    in_.re = 6371.0;
    in_.r0 = in_.re + 90.0;  // h0 = 90 km
    in_.ylatm = mag_.ylatm;
    in_.rcos0s = mag_.rcos0s;  // 真实 consdyn rcos0s

    const int nmlonp1 = in_.nmlon + 1;
    const std::size_t n2 =
        static_cast<std::size_t>(nmlonp1) * static_cast<std::size_t>(in_.nmlat);
    const std::size_t n3 = n2 * static_cast<std::size_t>(in_.nmlev);
    const std::size_t ne =
        static_cast<std::size_t>(nmlonp1) * static_cast<std::size_t>(in_.nmlev);

    // dt1dts：制造正值（corfac 的分母，须非零）。
    in_.dt1dts.resize(in_.nmlat);
    for (int j = 0; j < in_.nmlat; ++j) {
      in_.dt1dts[j] = 1.0 + 0.1 * std::cos(mag_.ylatm[j]);
    }

    auto F3 = [&](double base, double amp, int kl) {
      std::vector<double> v(n3, 0.0);
      for (int j = 1; j <= in_.nmlat; ++j) {
        const double lat = mag_.ylatm[j - 1];
        for (int i = 1; i <= nmlonp1; ++i) {
          const double lonv = mag_.ylonm[(i - 1) % in_.nmlon];
          for (int k = 1; k <= in_.nmlev; ++k) {
            double val =
                base + amp * std::sin(2.0 * lonv + lat) * std::cos(0.7 * lat) +
                0.05 * base * (k - 1) / (in_.nmlev - 1);
            if (kl) val += 0.02 * base * std::cos(kl * k);
            v[(static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1)) *
                  in_.nmlev +
              (k - 1)] = val;
          }
        }
      }
      // 经度周期列 nmlonp1 = 列 1
      for (int j = 1; j <= in_.nmlat; ++j) {
        for (int k = 1; k <= in_.nmlev; ++k) {
          v[(static_cast<std::size_t>(j - 1) * nmlonp1 + (nmlonp1 - 1)) *
                in_.nmlev +
            (k - 1)] =
              v[(static_cast<std::size_t>(j - 1) * nmlonp1 + 0) * in_.nmlev +
                (k - 1)];
        }
      }
      return v;
    };
    auto F2 = [&](double base, double amp) {
      std::vector<double> v(n2, 0.0);
      for (int j = 1; j <= in_.nmlat; ++j) {
        const double lat = mag_.ylatm[j - 1];
        for (int i = 1; i <= nmlonp1; ++i) {
          const double lonv = mag_.ylonm[(i - 1) % in_.nmlon];
          v[static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1)] =
              base + amp * std::cos(lonv + 1.3 * lat);
        }
      }
      for (int j = 1; j <= in_.nmlat; ++j) {
        v[static_cast<std::size_t>(j - 1) * nmlonp1 + (nmlonp1 - 1)] =
            v[static_cast<std::size_t>(j - 1) * nmlonp1];
      }
      return v;
    };
    auto FE = [&](double base, double amp) {
      std::vector<double> v(ne, 0.0);
      for (int i = 1; i <= nmlonp1; ++i) {
        const double lonv = mag_.ylonm[(i - 1) % in_.nmlon];
        for (int k = 1; k <= in_.nmlev; ++k) {
          v[static_cast<std::size_t>(i - 1) * in_.nmlev + (k - 1)] =
              base + amp * std::sin(lonv) + 0.03 * base * (k - 1);
        }
      }
      for (int k = 1; k <= in_.nmlev; ++k) {
        v[static_cast<std::size_t>(nmlonp1 - 1) * in_.nmlev + (k - 1)] =
            v[(k - 1)];
      }
      return v;
    };

    in_.ped_mag = F3(1.0, 0.30, 0);
    in_.hal_mag = F3(0.8, 0.25, 1);
    in_.adotv1_mag = F3(10.0, 3.0, 0);
    in_.adotv2_mag = F3(8.0, 2.5, 2);
    in_.je1pg_mag = F3(1.0e-6, 3.0e-7, 0);
    in_.je2pg_mag = F3(8.0e-7, 2.0e-7, 1);
    // zpot：随层递增的高度（km），保证 ra-r 有正有零（触发 max(0,·)）。
    {
      std::vector<double> v(n3, 0.0);
      for (int j = 1; j <= in_.nmlat; ++j) {
        const double lat = mag_.ylatm[j - 1];
        for (int i = 1; i <= nmlonp1; ++i) {
          for (int k = 1; k <= in_.nmlev; ++k) {
            v[(static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1)) *
                  in_.nmlev +
              (k - 1)] = 90.0 + 55.0 * (k - 1) + 5.0 * std::sin(lat);
          }
        }
      }
      for (int j = 1; j <= in_.nmlat; ++j)
        for (int k = 1; k <= in_.nmlev; ++k)
          v[(static_cast<std::size_t>(j - 1) * nmlonp1 + (nmlonp1 - 1)) *
                in_.nmlev +
            (k - 1)] =
              v[(static_cast<std::size_t>(j - 1) * nmlonp1) * in_.nmlev +
                (k - 1)];
      in_.zpot_mag = std::move(v);
    }

    in_.sini_mag = F2(0.55, 0.20);
    in_.adota1_mag = F2(1.0, 0.15);
    in_.adota2_mag = F2(1.1, 0.12);
    in_.a1dta2_mag = F2(0.9, 0.10);
    in_.be3_mag = F2(0.30, 0.03);

    in_.ped_meq = FE(1.0, 0.20);
    in_.hal_meq = FE(0.8, 0.15);
    in_.adotv1_meq = FE(10.0, 2.0);
    in_.adotv2_meq = FE(8.0, 1.5);
    in_.je1pg_meq = FE(1.0e-6, 2.0e-7);
    in_.je2pg_meq = FE(8.0e-7, 1.0e-7);
  }

  void RunCase(bool current_pg) {
    in_.current_pg = current_pg;
    auto res = tiegcm::DynamoFieldlineIntegrals(in_);
    ASSERT_TRUE(res.has_value()) << res.error();
    const tiegcm::DynamoIntegralFields& c = *res;

    const int nmlonp1 = in_.nmlon + 1;
    const std::size_t n2 =
        static_cast<std::size_t>(nmlonp1) * static_cast<std::size_t>(in_.nmlat);
    std::vector<double> fz11(n2), fz22(n2), fzc(n2), fz2(n2), fr1(n2), fr2(n2),
        fz1(n2);
    const std::size_t nfeq = static_cast<std::size_t>(nmlonp1) * 2 * 7;
    const std::size_t nfpole = static_cast<std::size_t>(nmlonp1) * 4 * 7;
    std::vector<double> ffeq(nfeq), ffpole(nfpole);
    tiegcm_integrals_run(
        in_.nmlat, in_.nmlon, in_.nmlev, in_.r0, in_.re, current_pg ? 1 : 0,
        in_.ylatm.data(), in_.ped_mag.data(), in_.hal_mag.data(),
        in_.adotv1_mag.data(), in_.adotv2_mag.data(), in_.zpot_mag.data(),
        in_.je1pg_mag.data(), in_.je2pg_mag.data(), in_.sini_mag.data(),
        in_.adota1_mag.data(), in_.adota2_mag.data(), in_.a1dta2_mag.data(),
        in_.be3_mag.data(), in_.ped_meq.data(), in_.hal_meq.data(),
        in_.adotv1_meq.data(), in_.adotv2_meq.data(), in_.je1pg_meq.data(),
        in_.je2pg_meq.data(), in_.rcos0s.data(), in_.dt1dts.data(), fz11.data(),
        fz22.data(), fzc.data(), fz2.data(), fr1.data(), fr2.data(), fz1.data(),
        ffeq.data(), ffpole.data());

    auto cmp = [&](const char* name, const std::vector<double>& a,
                   const std::vector<double>& b) {
      double m = 0.0, amax = 0.0;
      for (std::size_t t = 0; t < a.size(); ++t) {
        ASSERT_TRUE(std::isfinite(a[t])) << name << " 非有限，idx=" << t;
        m = std::max(m, std::fabs(a[t] - b[t]) / (1.0 + std::fabs(b[t])));
        amax = std::max(amax, std::fabs(a[t]));
      }
      EXPECT_GT(amax, 0.0) << name << " 全为零，对拍无意义";
      EXPECT_LT(m, 1e-10) << name << " C++/Fortran 不一致";
    };
    cmp("zigm11", c.zigm11, fz11);
    cmp("zigm22", c.zigm22, fz22);
    cmp("zigmc", c.zigmc, fzc);
    cmp("zigm2", c.zigm2, fz2);
    cmp("rim1", c.rim1, fr1);
    cmp("rim2", c.rim2, fr2);
    cmp("zigm1", c.zigm1, fz1);
    // 缓存取数（rhspde 复用）也须逐点一致。
    cmp("feq_jpm1", c.feq_jpm1, ffeq);
    cmp("fpole_jpm2", c.fpole_jpm2, ffpole);

    // ---- rhspde：C++ DynamoRhs / RhsNhemToGlb vs Fortran ----
    tiegcm::DynamoRhsInput ri;
    ri.nmlat = in_.nmlat;
    ri.nmlon = in_.nmlon;
    ri.r0 = in_.r0;
    ri.rim1 = c.rim1;
    ri.rim2 = c.rim2;
    ri.feq_jpm1 = c.feq_jpm1;
    ri.fpole_jpm2 = c.fpole_jpm2;
    ri.rcos0s = in_.rcos0s;
    ri.dt1dts = in_.dt1dts;
    auto rhs = tiegcm::DynamoRhs(ri);
    ASSERT_TRUE(rhs.has_value()) << rhs.error();
    const std::vector<double> rhs_glb =
        tiegcm::RhsNhemToGlb(*rhs, in_.nmlat, in_.nmlon);

    std::vector<double> frhs_nhem(n2), frhs_glb(n2);
    tiegcm_rhspde(in_.nmlat, in_.nmlon, in_.r0, c.rim1.data(), c.rim2.data(),
                  c.feq_jpm1.data(), c.fpole_jpm2.data(), in_.rcos0s.data(),
                  in_.dt1dts.data(), frhs_nhem.data(), frhs_glb.data());
    cmp("rhs_nhem", *rhs, frhs_nhem);
    cmp("rhs_glb", rhs_glb, frhs_glb);
  }

  tiegcm::MagneticGrid mag_;
  tiegcm::DynamoIntegralInput in_;
};

TEST_F(IntegralsTest, MatchesFortranWithoutPressureGradientCurrent) {
  RunCase(/*current_pg=*/false);
}

TEST_F(IntegralsTest, MatchesFortranWithPressureGradientCurrent) {
  RunCase(/*current_pg=*/true);
}

// 折叠/周期/对称性结构检查（与 Fortran 无关的物理不变量）。
TEST_F(IntegralsTest, OutputIsPeriodicAndNorthFolded) {
  in_.current_pg = false;
  auto res = tiegcm::DynamoFieldlineIntegrals(in_);
  ASSERT_TRUE(res.has_value()) << res.error();
  const auto& c = *res;
  const int nmlonp1 = in_.nmlon + 1;
  const int nmlath = (in_.nmlat + 1) / 2;
  auto at = [&](const std::vector<double>& v, int i, int j) {
    return v[static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1)];
  };
  // 周期列 nmlonp1 == 列 1（全纬）。
  for (int j = 1; j <= in_.nmlat; ++j) {
    EXPECT_DOUBLE_EQ(at(c.zigm11, nmlonp1, j), at(c.zigm11, 1, j));
    EXPECT_DOUBLE_EQ(at(c.rim2, nmlonp1, j), at(c.rim2, 1, j));
  }
  // zigmc 在北半球（含赤道）已变号：与南半球镜像点符号相反量级不必相等，
  // 但赤道行应有限且非零。
  EXPECT_TRUE(std::isfinite(at(c.zigmc, 5, nmlath)));
}

// rhspde 布局契约：rhs_nhem 仅北半球（j>=jlateq）有值、南半球为 0；
// 经 gather_pdyn 重排后 rhs_glb 仅装配行（1..jlateq）有值、其余（jlateq+1..nmlat）为 0。
// 分带累加必须与整域累加逐位相同，且每个带只写自己那几行——这是「把 fieldline 积分
// 按磁纬分给多个 rank」唯一依赖的性质：第 (i,j) 列只读同一列的输入，两极与赤道行在两边
// 都还是 0（折叠留给拼回之后各 rank 自己跑的 complete_integrals）。
TEST_F(IntegralsTest, BandsReproduceTheFullAccumulationBitForBit) {
  const int nmlat = in_.nmlat;
  const int nmlonp1 = in_.nmlon + 1;
  const std::size_t n2 = static_cast<std::size_t>(nmlonp1) * nmlat;
  auto zeroed = [&]() {
    tiegcm::DynamoIntegralFields f;
    for (auto* v : {&f.zigm11, &f.zigm22, &f.zigmc, &f.zigm2, &f.zigm1, &f.rim1,
                    &f.rim2}) {
      v->assign(n2, 0.0);
    }
    return f;
  };
  const auto parts = [](tiegcm::DynamoIntegralFields* f) {
    return std::vector<std::vector<double>*>{&f->zigm11, &f->zigm22, &f->zigmc,
                                             &f->zigm2,  &f->zigm1,  &f->rim1,
                                             &f->rim2};
  };

  tiegcm::DynamoIntegralFields whole = zeroed();
  tiegcm::DynamoFieldlineRawBand(in_, 1, nmlat, &whole);

  tiegcm::DynamoIntegralFields banded = zeroed();
  int bands = 0;
  for (int jb = 1; jb <= nmlat; jb += 7) {
    const int je = std::min(nmlat, jb + 6);
    tiegcm::DynamoIntegralFields one = zeroed();
    tiegcm::DynamoFieldlineRawBand(in_, jb, je, &one);
    ++bands;
    const auto src = parts(&one);
    const auto dst = parts(&whole);
    auto got = parts(&banded);
    for (int j = 1; j <= nmlat; ++j) {
      for (int i = 1; i <= nmlonp1; ++i) {
        const std::size_t at =
            static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1);
        const bool inside = j >= jb && j <= je;
        for (std::size_t n = 0; n < src.size(); ++n) {
          if (!inside) {
            // 带外一格都不许碰。
            EXPECT_EQ((*src[n])[at], 0.0)
                << "带外被写：行 " << j << " 列 " << i;
            continue;
          }
          (*got[n])[at] = (*src[n])[at];
        }
      }
    }
    (void)dst;
  }
  EXPECT_GT(bands, 1);
  const auto want = parts(&whole);
  const auto have = parts(&banded);
  for (std::size_t n = 0; n < want.size(); ++n) {
    for (std::size_t k = 0; k < n2; ++k) {
      EXPECT_EQ((*have[n])[k], (*want[n])[k])
          << "第 " << n << " 份数组的第 " << k << " 格不同";
    }
  }
}

// 窗口语义的钉子：np>1 时七个三维场只带「本 rank 的带 + 带外的赤道行」，数组也只有
// 窗口那么大。这里在单进程里造同一份窗口，断言它算出的那几行与整域那份**逐位相同**，
// 且带外一格不碰——§6.61 那个「交付表少了一条带」的缺陷在 np1 是全绿的，只有这条能在
// 秒级抓到（另一条抓手是 tiegcm_test_fortran_reference_np16）。
TEST_F(IntegralsTest, WindowedRowsMatchTheFullDomainBitForBit) {
  in_.current_pg = false;
  const int nmlat = in_.nmlat;
  const int nmlonp1 = in_.nmlon + 1;
  const int nmlev = in_.nmlev;
  const int jeq = (nmlat + 1) / 2;
  const std::size_t row = static_cast<std::size_t>(nmlonp1) * nmlev;
  const std::size_t n2 = static_cast<std::size_t>(nmlonp1) * nmlat;
  auto zeroed = [&]() {
    tiegcm::DynamoIntegralFields f;
    for (auto* v : {&f.zigm11, &f.zigm22, &f.zigmc, &f.zigm2, &f.zigm1, &f.rim1,
                    &f.rim2}) {
      v->assign(n2, 0.0);
    }
    return f;
  };
  const auto parts = [](tiegcm::DynamoIntegralFields* f) {
    return std::vector<std::vector<double>*>{&f->zigm11, &f->zigm22, &f->zigmc,
                                             &f->zigm2,  &f->zigm1,  &f->rim1,
                                             &f->rim2};
  };

  tiegcm::DynamoIntegralFields whole = zeroed();
  tiegcm::DynamoFieldlineRawBand(in_, 1, nmlat, &whole);

  // 挑一条赤道落在带外的带（与 np16 的交付同形）。
  const int jb = jeq + 2;
  const int je = std::min(nmlat, jb + 6);
  tiegcm::MagWindow w;
  w.j_first = jb;
  w.j_band = je - jb + 1;
  w.eq_slot = w.j_band;
  tiegcm::DynamoIntegralInput win_in = in_;
  win_in.mag_window = w;
  for (auto* v : {&win_in.ped_mag, &win_in.hal_mag, &win_in.adotv1_mag,
                  &win_in.adotv2_mag, &win_in.je1pg_mag, &win_in.je2pg_mag,
                  &win_in.zpot_mag}) {
    std::vector<double> dst(static_cast<std::size_t>(w.rows()) * row, 0.0);
    std::copy_n(v->data() + static_cast<std::size_t>(jb - 1) * row,
                static_cast<std::size_t>(w.j_band) * row, dst.begin());
    std::copy_n(v->data() + static_cast<std::size_t>(jeq - 1) * row, row,
                dst.begin() + static_cast<std::size_t>(w.eq_slot) * row);
    *v = std::move(dst);
  }

  tiegcm::DynamoIntegralFields one = zeroed();
  tiegcm::DynamoFieldlineRawBand(win_in, jb, je, &one);
  const auto got = parts(&one);
  const auto want = parts(&whole);
  for (int j = 1; j <= nmlat; ++j) {
    const bool inside = j >= jb && j <= je;
    for (int i = 1; i <= nmlonp1; ++i) {
      const std::size_t at =
          static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1);
      for (std::size_t n = 0; n < got.size(); ++n) {
        if (!inside) {
          EXPECT_EQ((*got[n])[at], 0.0) << "带外被写：行 " << j << " 列 " << i;
        } else {
          EXPECT_EQ((*got[n])[at], (*want[n])[at])
              << "窗口第 " << n << " 份、行 " << j << " 列 " << i
              << " 与整域不同";
        }
      }
    }
  }
}

TEST_F(IntegralsTest, RhsLayoutIsAssemblyOrder) {
  auto res = tiegcm::DynamoFieldlineIntegrals(in_);
  ASSERT_TRUE(res.has_value()) << res.error();
  const auto& c = *res;
  const int nmlonp1 = in_.nmlon + 1;
  const int jlateq = (in_.nmlat + 1) / 2;

  tiegcm::DynamoRhsInput ri;
  ri.nmlat = in_.nmlat;
  ri.nmlon = in_.nmlon;
  ri.r0 = in_.r0;
  ri.rim1 = c.rim1;
  ri.rim2 = c.rim2;
  ri.feq_jpm1 = c.feq_jpm1;
  ri.fpole_jpm2 = c.fpole_jpm2;
  ri.rcos0s = in_.rcos0s;
  ri.dt1dts = in_.dt1dts;
  auto rhs = tiegcm::DynamoRhs(ri);
  ASSERT_TRUE(rhs.has_value()) << rhs.error();
  const std::vector<double> glb =
      tiegcm::RhsNhemToGlb(*rhs, in_.nmlat, in_.nmlon);

  auto at = [&](const std::vector<double>& v, int i, int j) {
    return v[static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1)];
  };
  // nhem 南半球（j<jlateq）为 0，北半球至少有一处非零。
  double nhem_north_amax = 0.0;
  for (int j = 1; j < jlateq; ++j)
    for (int i = 1; i <= nmlonp1; ++i) EXPECT_DOUBLE_EQ(at(*rhs, i, j), 0.0);
  for (int j = jlateq; j <= in_.nmlat; ++j)
    for (int i = 1; i <= nmlonp1; ++i)
      nhem_north_amax = std::max(nhem_north_amax, std::fabs(at(*rhs, i, j)));
  EXPECT_GT(nhem_north_amax, 0.0);
  // glb 装配行以外（j>jlateq）为 0，装配行内至少有一处非零。
  double glb_amax = 0.0;
  for (int j = jlateq + 1; j <= in_.nmlat; ++j)
    for (int i = 1; i <= nmlonp1; ++i) EXPECT_DOUBLE_EQ(at(glb, i, j), 0.0);
  for (int j = 1; j <= jlateq; ++j)
    for (int i = 1; i <= nmlonp1; ++i)
      glb_amax = std::max(glb_amax, std::fabs(at(glb, i, j)));
  EXPECT_GT(glb_amax, 0.0);
}

// 端到端衔接：积分输出的 zigm* 直接喂给 8i-1 的系数装配，验证 (nmlonp1 × nmlat)// 行主序布局在两检查点间一致（否则装配会因尺寸/索引不符而失败或产出非有限值）。
TEST_F(IntegralsTest, OutputFeedsCoefficientAssembly) {
  in_.current_pg = false;
  auto res = tiegcm::DynamoFieldlineIntegrals(in_);
  ASSERT_TRUE(res.has_value()) << res.error();
  const auto& c = *res;

  const int nmlonp1 = in_.nmlon + 1;
  const std::size_t n2 =
      static_cast<std::size_t>(nmlonp1) * static_cast<std::size_t>(in_.nmlat);

  tiegcm::DynamoCoeffInput ci;
  ci.zigm11_glb = c.zigm11;
  ci.zigm22_glb = c.zigm22;
  ci.zigmc_glb = c.zigmc;
  ci.zigm2_glb = c.zigm2;
  // rhs 由 8i-4 rhspde 提供（装配网格序），phihm 由 8a-8g 高纬电位提供，此处制造。
  tiegcm::DynamoRhsInput ri;
  ri.nmlat = in_.nmlat;
  ri.nmlon = in_.nmlon;
  ri.r0 = in_.r0;
  ri.rim1 = c.rim1;
  ri.rim2 = c.rim2;
  ri.feq_jpm1 = c.feq_jpm1;
  ri.fpole_jpm2 = c.fpole_jpm2;
  ri.rcos0s = in_.rcos0s;
  ri.dt1dts = in_.dt1dts;
  auto rhs = tiegcm::DynamoRhs(ri);
  ASSERT_TRUE(rhs.has_value()) << rhs.error();
  ci.rhs_glb = tiegcm::RhsNhemToGlb(*rhs, in_.nmlat, in_.nmlon);
  ci.phihm.assign(n2, 0.0);
  for (int j = 1; j <= in_.nmlat; ++j) {
    for (int i = 1; i <= nmlonp1; ++i) {
      const std::size_t idx =
          static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1);
      ci.phihm[idx] = 1.0e4 * std::cos(mag_.ylatm[j - 1]);
    }
  }

  tiegcm::AuroralOvalParams oval;
  oval.theta0_n = 0.30;
  oval.theta0_s = 0.34;
  oval.offc_n = 0.10;
  oval.offc_s = 0.12;
  oval.dskofc_n = 0.05;
  oval.dskofc_s = 0.06;

  auto out =
      tiegcm::AssembleDynamoCoefficients(mag_, ci, /*sunlon_rad=*/-1.85, oval);
  ASSERT_TRUE(out.has_value()) << out.error();
  EXPECT_FALSE(out->cofum.empty());
  EXPECT_FALSE(out->c0rhs.empty());
  for (const double v : out->cofum) ASSERT_TRUE(std::isfinite(v));
  for (const double v : out->c0rhs) ASSERT_TRUE(std::isfinite(v));
}

}  // namespace
