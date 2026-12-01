// End-to-end pdynamo orchestration. BlendHighLatPotential is verified with closed-form indexing;
// RunPdynamo runs integrals -> assembly -> direct solve -> Southern Hemisphere high-lat blend -> pthreed
// using manufactured conductivities on the one-day magnetic grid, checking interior residual, North Pole Dirichlet, and longitude periodicity.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "dynamo.h"
#include "dynamo_pthreed.h"
#include "heelis.h"
#include "mag_grid.h"
#include "test_data.h"

namespace {

constexpr int kSlotDi[9] = {+1, +1, 0, -1, -1, -1, 0, +1, 0};
constexpr int kSlotDj[9] = {0, +1, +1, +1, 0, -1, -1, -1, 0};

std::size_t Idx2(int nmlonp1, int i, int j) {
  return static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1);
}

TEST(BlendHighLatPotential, PfracOneLeavesRim) {
  constexpr int kNmlat = 5;
  constexpr int kNmlon = 4;
  constexpr int kNmlonp1 = kNmlon + 1;
  constexpr int kNmlath = (kNmlat + 1) / 2;
  const std::size_t n2 = static_cast<std::size_t>(kNmlonp1) * kNmlat;
  std::vector<double> rim(n2), phihm(n2);
  for (int j = 1; j <= kNmlat; ++j) {
    for (int i = 1; i <= kNmlonp1; ++i) {
      rim[Idx2(kNmlonp1, i, j)] = 100.0 * j + i;
      phihm[Idx2(kNmlonp1, i, j)] = 10.0 * j + i;
    }
  }
  const std::vector<double> pfrac(static_cast<std::size_t>(kNmlonp1) * kNmlath,
                                  1.0);
  auto out = tiegcm::BlendHighLatPotential(kNmlat, kNmlon, rim, pfrac, phihm);
  ASSERT_TRUE(out.has_value()) << out.error();
  for (std::size_t t = 0; t < n2; ++t) EXPECT_DOUBLE_EQ((*out)[t], rim[t]);
}

TEST(BlendHighLatPotential, SouthGetsConjugateDifference) {
  constexpr int kNmlat = 5;
  constexpr int kNmlon = 4;
  constexpr int kNmlonp1 = kNmlon + 1;
  constexpr int kNmlath = 3;
  const std::size_t n2 = static_cast<std::size_t>(kNmlonp1) * kNmlat;
  std::vector<double> rim(n2), phihm(n2);
  for (int j = 1; j <= kNmlat; ++j) {
    for (int i = 1; i <= kNmlonp1; ++i) {
      rim[Idx2(kNmlonp1, i, j)] = 100.0 * j + i;
      phihm[Idx2(kNmlonp1, i, j)] = 10.0 * j + 0.5 * i;
    }
  }
  // pfrac: j=1 equator = 1, j=2 = 0.5, j=3 pole = 0.
  std::vector<double> pfrac(static_cast<std::size_t>(kNmlonp1) * kNmlath, 0.0);
  for (int i = 1; i <= kNmlonp1; ++i) {
    pfrac[Idx2(kNmlonp1, i, 1)] = 1.0;
    pfrac[Idx2(kNmlonp1, i, 2)] = 0.5;
    pfrac[Idx2(kNmlonp1, i, 3)] = 0.0;
  }

  auto out = tiegcm::BlendHighLatPotential(kNmlat, kNmlon, rim, pfrac, phihm);
  ASSERT_TRUE(out.has_value()) << out.error();

  auto at = [&](const std::vector<double>& v, int i, int j) {
    return v[Idx2(kNmlonp1, i, j)];
  };
  for (int i = 1; i <= kNmlonp1; ++i) {
    // j=1 South Pole, js=3, pfrac=0: add phihm conjugate difference.
    EXPECT_DOUBLE_EQ(at(*out, i, 1),
                     at(rim, i, 1) + (at(phihm, i, 1) - at(phihm, i, 5)));
    // j=2, js=2, pfrac=0.5.
    EXPECT_DOUBLE_EQ(at(*out, i, 2),
                     at(rim, i, 2) + 0.5 * (at(phihm, i, 2) - at(phihm, i, 4)));
    // j=3 equator, js=1, pfrac=1, and conjugate is itself.
    EXPECT_DOUBLE_EQ(at(*out, i, 3), at(rim, i, 3));
    // Northern Hemisphere retains the solver solution.
    EXPECT_DOUBLE_EQ(at(*out, i, 4), at(rim, i, 4));
    EXPECT_DOUBLE_EQ(at(*out, i, 5), at(rim, i, 5));
  }
}

TEST(BlendHighLatPotential, RejectsEvenLatitudeCount) {
  const std::vector<double> empty;
  auto out = tiegcm::BlendHighLatPotential(4, 4, empty, empty, empty);
  EXPECT_FALSE(out.has_value());
}

class PdynamoChainTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto grid = tiegcm::testing::LoadOneDayGrid();
    ASSERT_TRUE(grid.has_value()) << grid.error();
    mag_ = tiegcm::MagneticGrid::FromGrid(*grid);

    in_.integrals.nmlat = mag_.nmlat;
    in_.integrals.nmlon = mag_.nmlon;
    in_.integrals.nmlev = 8;
    // Same as test_integrals: altitude and r0 are in km; converted to meters via r0*1e3 at the end of rhs.
    in_.integrals.re = 6371.0;
    in_.integrals.r0 = in_.integrals.re + 90.0;
    in_.integrals.current_pg = false;
    in_.integrals.ylatm = mag_.ylatm;
    in_.integrals.rcos0s = mag_.rcos0s;
    in_.sunlon_rad = -1.85;

    const int nmlat = mag_.nmlat;
    const int nmlon = mag_.nmlon;
    const int nmlonp1 = nmlon + 1;
    const int nmlev = in_.integrals.nmlev;
    const std::size_t n2 = static_cast<std::size_t>(nmlonp1) * nmlat;
    const std::size_t n3 = n2 * static_cast<std::size_t>(nmlev);
    const std::size_t ne = static_cast<std::size_t>(nmlonp1) * nmlev;

    in_.integrals.dt1dts.resize(nmlat);
    in_.dt0dts.resize(nmlat);
    for (int j = 0; j < nmlat; ++j) {
      const double lat = mag_.ylatm[j];
      in_.integrals.dt1dts[j] = 1.0 + 0.1 * std::cos(lat);
      in_.dt0dts[j] = 1.0 + 0.2 * std::cos(lat);
    }

    auto f3 = [&](double base, double amp) {
      std::vector<double> v(n3, 0.0);
      for (int j = 1; j <= nmlat; ++j) {
        const double lat = mag_.ylatm[j - 1];
        for (int i = 1; i <= nmlonp1; ++i) {
          const double lonv = mag_.ylonm[(i - 1) % nmlon];
          for (int k = 1; k <= nmlev; ++k) {
            v[(static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1)) * nmlev +
              (k - 1)] =
                base + amp * std::sin(2.0 * lonv + lat) * std::cos(0.7 * lat);
          }
        }
      }
      for (int j = 1; j <= nmlat; ++j) {
        for (int k = 1; k <= nmlev; ++k) {
          v[(static_cast<std::size_t>(j - 1) * nmlonp1 + (nmlonp1 - 1)) *
                nmlev +
            (k - 1)] =
              v[(static_cast<std::size_t>(j - 1) * nmlonp1) * nmlev + (k - 1)];
        }
      }
      return v;
    };
    auto f2 = [&](double base, double amp) {
      std::vector<double> v(n2, 0.0);
      for (int j = 1; j <= nmlat; ++j) {
        const double lat = mag_.ylatm[j - 1];
        for (int i = 1; i <= nmlonp1; ++i) {
          const double lonv = mag_.ylonm[(i - 1) % nmlon];
          v[Idx2(nmlonp1, i, j)] = base + amp * std::cos(lonv + 1.3 * lat);
        }
      }
      for (int j = 1; j <= nmlat; ++j) {
        v[Idx2(nmlonp1, nmlonp1, j)] = v[Idx2(nmlonp1, 1, j)];
      }
      return v;
    };
    auto fe = [&](double base, double amp) {
      std::vector<double> v(ne, 0.0);
      for (int i = 1; i <= nmlonp1; ++i) {
        const double lonv = mag_.ylonm[(i - 1) % nmlon];
        for (int k = 1; k <= nmlev; ++k) {
          v[static_cast<std::size_t>(i - 1) * nmlev + (k - 1)] =
              base + amp * std::sin(lonv) + 0.03 * base * (k - 1);
        }
      }
      for (int k = 1; k <= nmlev; ++k) {
        v[static_cast<std::size_t>(nmlonp1 - 1) * nmlev + (k - 1)] = v[k - 1];
      }
      return v;
    };

    in_.integrals.ped_mag = f3(1.0, 0.30);
    in_.integrals.hal_mag = f3(0.8, 0.25);
    in_.integrals.adotv1_mag = f3(10.0, 3.0);
    in_.integrals.adotv2_mag = f3(8.0, 2.5);
    in_.integrals.je1pg_mag.assign(n3, 0.0);
    in_.integrals.je2pg_mag.assign(n3, 0.0);
    {
      std::vector<double> z(n3, 0.0);
      for (int j = 1; j <= nmlat; ++j) {
        const double lat = mag_.ylatm[j - 1];
        for (int i = 1; i <= nmlonp1; ++i) {
          for (int k = 1; k <= nmlev; ++k) {
            z[(static_cast<std::size_t>(j - 1) * nmlonp1 + (i - 1)) * nmlev +
              (k - 1)] = 90.0 + 55.0 * (k - 1) + 5.0 * std::sin(lat);
          }
        }
      }
      for (int j = 1; j <= nmlat; ++j) {
        for (int k = 1; k <= nmlev; ++k) {
          z[(static_cast<std::size_t>(j - 1) * nmlonp1 + (nmlonp1 - 1)) *
                nmlev +
            (k - 1)] =
              z[(static_cast<std::size_t>(j - 1) * nmlonp1) * nmlev + (k - 1)];
        }
      }
      in_.integrals.zpot_mag = std::move(z);
    }
    in_.integrals.sini_mag = f2(0.55, 0.20);
    in_.integrals.adota1_mag = f2(1.0, 0.15);
    in_.integrals.adota2_mag = f2(1.1, 0.12);
    in_.integrals.a1dta2_mag = f2(0.9, 0.10);
    in_.integrals.be3_mag = f2(0.30, 0.03);
    in_.integrals.ped_meq = fe(1.0, 0.20);
    in_.integrals.hal_meq = fe(0.8, 0.15);
    in_.integrals.adotv1_meq = fe(10.0, 2.0);
    in_.integrals.adotv2_meq = fe(8.0, 1.5);
    in_.integrals.je1pg_meq.assign(ne, 0.0);
    in_.integrals.je2pg_meq.assign(ne, 0.0);

    // By!=0 so N/S phihm is asymmetric and the Southern Hemisphere blend term is nonzero.
    const tiegcm::HeelisParams heelis =
        tiegcm::AuroraConsHeelis(/*ctpoten=*/30.0, /*byimf=*/5.0, true);
    in_.oval.theta0_s = heelis.theta0[0];
    in_.oval.theta0_n = heelis.theta0[1];
    in_.oval.offc_s = heelis.offc[0];
    in_.oval.offc_n = heelis.offc[1];
    in_.oval.dskofc_s = heelis.dskofc[0];
    in_.oval.dskofc_n = heelis.dskofc[1];
    in_.phihm.assign(n2, 0.0);
    tiegcm::HeelisPotential(heelis, mag_.ylatm, mag_.ylonm, in_.sunlon_rad,
                            in_.phihm);
  }

  tiegcm::MagneticGrid mag_;
  tiegcm::PdynamoInput in_;
};

TEST_F(PdynamoChainTest, InteriorResidualPoleAndSouthBlend) {
  auto out = tiegcm::RunPdynamo(mag_, in_);
  ASSERT_TRUE(out.has_value()) << out.error();
  EXPECT_TRUE(out->pthreed.ed13d.empty());

  const int nmlat = mag_.nmlat;
  const int nmlon = mag_.nmlon;
  const int nmlonp1 = nmlon + 1;
  const int nmlat0 = (nmlat + 1) / 2;
  const auto& coef = out->coeffs;
  const auto& phi = out->potential.phi;
  ASSERT_EQ(phi.size(), static_cast<std::size_t>(nmlon) * nmlat0);
  ASSERT_EQ(coef.c0rhs.size(), static_cast<std::size_t>(nmlonp1) * nmlat0);

  double rel = 0.0;
  for (int j = 0; j < nmlat0 - 1; ++j) {
    for (int i = 0; i < nmlon; ++i) {
      double ax = 0.0;
      for (int slot = 0; slot < 9; ++slot) {
        const double c =
            coef.cofum[(static_cast<std::size_t>(j) * nmlonp1 + i) * 9 + slot];
        if (c == 0.0) continue;
        const int jj = j + kSlotDj[slot];
        if (jj < 0 || jj >= nmlat0) continue;
        const int ii = ((i + kSlotDi[slot]) % nmlon + nmlon) % nmlon;
        ax += c * phi[static_cast<std::size_t>(jj) * nmlon + ii];
      }
      const double rhs = coef.c0rhs[static_cast<std::size_t>(j) * nmlonp1 + i];
      rel = std::max(rel, std::fabs(ax - rhs) / (1.0 + std::fabs(rhs)));
    }
  }
  EXPECT_LT(rel, 1.0e-8) << "内点 cofum·φ 与装配右端不一致";

  const std::size_t pole = static_cast<std::size_t>(nmlat - 1) * nmlonp1;
  for (int i = 0; i < nmlon; ++i) {
    EXPECT_DOUBLE_EQ(phi[static_cast<std::size_t>(nmlat0 - 1) * nmlon + i],
                     in_.phihm[pole + i]);
  }

  // Northern Hemisphere and equator: phim2d equals the solver's full-latitude mirror (with periodic column).
  const int eq = nmlat0 - 1;
  for (int j = eq; j < nmlat; ++j) {
    for (int i = 0; i < nmlon; ++i) {
      EXPECT_DOUBLE_EQ(
          out->phim2d[static_cast<std::size_t>(j) * nmlonp1 + i],
          out->potential.phi_full[static_cast<std::size_t>(j) * nmlon + i]);
    }
  }

  // Southern Hemisphere high latitudes: when By!=0, the blend term pulls phim2d away from the symmetric solution.
  double south_delta = 0.0;
  for (int j = 0; j < eq; ++j) {
    for (int i = 0; i < nmlon; ++i) {
      const double rim =
          out->potential.phi_full[static_cast<std::size_t>(j) * nmlon + i];
      const double got = out->phim2d[static_cast<std::size_t>(j) * nmlonp1 + i];
      south_delta = std::max(south_delta, std::fabs(got - rim));
    }
  }
  EXPECT_GT(south_delta, 1.0);

  for (double v : out->phim2d) EXPECT_TRUE(std::isfinite(v));
  for (double v : out->potential.phi) EXPECT_TRUE(std::isfinite(v));
}

TEST_F(PdynamoChainTest, PthreedMatchesDirectCallAndIsPeriodic) {
  auto out = tiegcm::RunPdynamo(mag_, in_);
  ASSERT_TRUE(out.has_value()) << out.error();

  tiegcm::PthreedInput pth;
  pth.nmlat = mag_.nmlat;
  pth.nmlon = mag_.nmlon;
  pth.nmlev = in_.integrals.nmlev;
  pth.re = in_.integrals.re;
  pth.r0 = in_.integrals.r0;
  pth.phim2d = out->phim2d;
  pth.zpotm3d = in_.integrals.zpot_mag;
  pth.ylatm = in_.integrals.ylatm;
  pth.dt0dts = in_.dt0dts;
  pth.dt1dts = in_.integrals.dt1dts;
  pth.rcos0s = in_.integrals.rcos0s;
  pth.table2 = mag_.table2;
  auto direct = tiegcm::DynamoPthreed(pth);
  ASSERT_TRUE(direct.has_value()) << direct.error();

  auto same = [](const std::vector<double>& a, const std::vector<double>& b) {
    EXPECT_EQ(a.size(), b.size());
    const std::size_t n = std::min(a.size(), b.size());
    for (std::size_t t = 0; t < n; ++t) {
      EXPECT_TRUE(std::isfinite(a[t]));
      EXPECT_DOUBLE_EQ(a[t], b[t]);
    }
  };
  same(out->pthreed.phim3d, direct->phim3d);
  // Production entry produces only phim3d: the other five fields are unread, so neither computed nor allocated (doc 20 §6.99).
  // `direct` goes through the serial reference entry producing all six fields; field-by-field parity is covered by `test_pthreed`.
  EXPECT_TRUE(out->pthreed.ed13d.empty());
  EXPECT_TRUE(out->pthreed.ed23d.empty());
  EXPECT_TRUE(out->pthreed.ephi3d.empty());
  EXPECT_TRUE(out->pthreed.elam3d.empty());
  EXPECT_TRUE(out->pthreed.emz3d.empty());
  EXPECT_TRUE(out->pthreed.ed1.empty());

  const int nmlonp1 = mag_.nmlon + 1;
  const int nmlev = in_.integrals.nmlev;
  for (int j = 1; j <= mag_.nmlat; ++j) {
    EXPECT_DOUBLE_EQ(out->phim2d[Idx2(nmlonp1, nmlonp1, j)],
                     out->phim2d[Idx2(nmlonp1, 1, j)]);
    for (int k = 1; k <= nmlev; ++k) {
      const std::size_t a =
          (Idx2(nmlonp1, nmlonp1, j)) * static_cast<std::size_t>(nmlev) +
          (k - 1);
      const std::size_t b =
          (Idx2(nmlonp1, 1, j)) * static_cast<std::size_t>(nmlev) + (k - 1);
      EXPECT_DOUBLE_EQ(out->pthreed.phim3d[a], out->pthreed.phim3d[b]);
    }
  }

  // Polar rows of phim3d are constant in longitude.
  for (int pole : {1, mag_.nmlat}) {
    for (int k = 1; k <= nmlev; ++k) {
      const double v0 =
          out->pthreed
              .phim3d[Idx2(nmlonp1, 1, pole) * static_cast<std::size_t>(nmlev) +
                      (k - 1)];
      for (int i = 2; i <= mag_.nmlon; ++i) {
        const double v =
            out->pthreed.phim3d[Idx2(nmlonp1, i, pole) *
                                    static_cast<std::size_t>(nmlev) +
                                (k - 1)];
        EXPECT_NEAR(v, v0, 1.0e-8 * (1.0 + std::fabs(v0)));
      }
    }
  }
}

TEST_F(PdynamoChainTest, MagneticElectricFillsEdWithoutChangingPhim3d) {
  auto plain = tiegcm::RunPdynamo(mag_, in_);
  auto full = tiegcm::RunPdynamo(mag_, in_, true);
  ASSERT_TRUE(plain.has_value()) << plain.error();
  ASSERT_TRUE(full.has_value()) << full.error();
  ASSERT_EQ(plain->pthreed.phim3d, full->pthreed.phim3d);
  EXPECT_TRUE(plain->pthreed.ed13d.empty());
  EXPECT_EQ(full->pthreed.ed13d.size(), full->pthreed.phim3d.size());
  EXPECT_EQ(full->pthreed.ed23d.size(), full->pthreed.phim3d.size());
  EXPECT_FALSE(full->phim2d.empty());
}

}  // namespace
