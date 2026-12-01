// Verify direct solver for pdynamo potential equation (PotentialSolver / EigenSparseLU).
// Method: Manufactured Solution (MMS) -- given a known smooth phi and a strictly diagonally
// dominant 9-point stencil, compute rhs=A*phi using the exact same neighbor mapping as the
// solver, then solve back and verify pointwise recovery of phi (up to roundoff).
// Also tests: longitudinal periodic consistency for zonal problems, exact north-pole Dirichlet,
// N-S mirror symmetry of phi_full, and discrete maximum principle for M-matrices when rhs=0
// (solution bounded by north-pole boundary values).
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <format>
#include <utility>
#include <vector>

#include "potential_solver.h"
#include "test_data.h"

namespace {

using tiegcm::testing::kPi;

// Stencil slot neighbor offsets, matching potential_solver.cc.
constexpr int kDi[9] = {+1, +1, 0, -1, -1, -1, 0, +1, 0};
constexpr int kDj[9] = {0, +1, +1, +1, 0, -1, -1, -1, 0};

int Wrap(int i, int n) { return ((i % n) + n) % n; }

// Known smooth solution: integer zonal wavenumbers (periodic), arbitrary in latitude.
double KnownPhi(int i, int j, int nmlon, int nmlat0) {
  const double x = 2.0 * kPi * i / nmlon;
  const double t = static_cast<double>(j) / (nmlat0 - 1);  // 0 equator -> 1 north pole
  return 5.0 + 1.7 * std::sin(2.0 * x) * std::cos(0.5 * kPi * t) +
         0.9 * std::cos(3.0 * x) * (0.2 + 0.8 * t * t) +
         0.4 * std::sin(x) * std::sin(2.0 * kPi * t);
}

// Strictly diagonally dominant M-matrix stencil (varying across slots and points), SW/S/SE zeroed at equator row.
void FillDominantStencil(tiegcm::PotentialSystem& s) {
  for (int j = 0; j < s.nmlat0; ++j) {
    for (int i = 0; i < s.nmlon; ++i) {
      const std::size_t base = (static_cast<std::size_t>(j) * s.nmlon + i) * 9;
      if (j == s.nmlat0 - 1) {  // pole row overwritten by Dirichlet; fill arbitrary values
        for (int k = 0; k < 9; ++k) s.cofum[base + k] = 0.0;
        s.cofum[base + 8] = 1.0;
        continue;
      }
      double sum = 0.0;
      for (int slot = 0; slot < 8; ++slot) {
        double c = 0.0;
        const bool equator_s = (j == 0) && (slot == 5 || slot == 6 || slot == 7);
        if (!equator_s) {
          c = 1.0 + 0.13 * slot + 0.07 * ((i * 3 + j * 5 + slot) % 11);
        }
        s.cofum[base + slot] = c;
        sum += c;
      }
      s.cofum[base + 8] = -sum - 2.0;  // center, strictly dominant
    }
  }
}

// Compute rhs on interior rows from known phi using the exact solver neighbor mapping.
void FillRhsFromPhi(const tiegcm::PotentialSystem& s,
                    const std::vector<double>& phi, std::vector<double>& rhs) {
  for (int j = 0; j < s.nmlat0; ++j) {
    for (int i = 0; i < s.nmlon; ++i) {
      const std::size_t idx = static_cast<std::size_t>(j) * s.nmlon + i;
      if (j == s.nmlat0 - 1) {
        rhs[idx] = 0.0;  // pole row overwritten by pole_phi
        continue;
      }
      double acc = 0.0;
      for (int slot = 0; slot < 9; ++slot) {
        const double c = s.Cof(i, j, slot);
        if (c == 0.0) continue;
        const int jj = j + kDj[slot];
        if (jj < 0 || jj >= s.nmlat0) continue;
        const int ii = Wrap(i + kDi[slot], s.nmlon);
        acc += c * phi[static_cast<std::size_t>(jj) * s.nmlon + ii];
      }
      rhs[idx] = acc;
    }
  }
}

std::vector<double> MakeKnownField(int nmlon, int nmlat0) {
  std::vector<double> phi(static_cast<std::size_t>(nmlon) * nmlat0);
  for (int j = 0; j < nmlat0; ++j)
    for (int i = 0; i < nmlon; ++i)
      phi[static_cast<std::size_t>(j) * nmlon + i] =
          KnownPhi(i, j, nmlon, nmlat0);
  return phi;
}

tiegcm::PotentialSystem MakeMmsSystem(int nmlon, int nmlat0) {
  tiegcm::PotentialSystem s;
  s.nmlon = nmlon;
  s.nmlat0 = nmlat0;
  s.cofum.assign(static_cast<std::size_t>(nmlon) * nmlat0 * 9, 0.0);
  s.rhs.assign(static_cast<std::size_t>(nmlon) * nmlat0, 0.0);
  s.pole_phi.resize(nmlon);

  const std::vector<double> known = MakeKnownField(nmlon, nmlat0);
  FillDominantStencil(s);
  FillRhsFromPhi(s, known, s.rhs);
  for (int i = 0; i < nmlon; ++i) {
    s.pole_phi[i] = KnownPhi(i, nmlat0 - 1, nmlon, nmlat0);
  }
  return s;
}

// Zonal dominant stencil and field depending only on j to verify longitudinal periodic wrap consistency.
tiegcm::PotentialSystem MakeZonalSystem(int nmlon, int nmlat0,
                                        std::vector<double>* phi_out) {
  auto zonal = [&](int j) {
    const double t = static_cast<double>(j) / (nmlat0 - 1);
    return 3.0 + 2.0 * t - 1.5 * t * t;
  };
  tiegcm::PotentialSystem s;
  s.nmlon = nmlon;
  s.nmlat0 = nmlat0;
  s.cofum.assign(static_cast<std::size_t>(nmlon) * nmlat0 * 9, 0.0);
  s.rhs.assign(static_cast<std::size_t>(nmlon) * nmlat0, 0.0);
  s.pole_phi.assign(nmlon, 0.0);

  for (int j = 0; j < nmlat0; ++j) {
    for (int i = 0; i < nmlon; ++i) {
      const std::size_t base = (static_cast<std::size_t>(j) * nmlon + i) * 9;
      for (int k = 0; k < 9; ++k) s.cofum[base + k] = 0.0;
      if (j == nmlat0 - 1) {
        s.cofum[base + 8] = 1.0;
        continue;
      }
      const double ce = 1.0 + 0.1 * j;
      const double cn = 2.0 + 0.05 * j;
      s.cofum[base + 0] = ce;  // E
      s.cofum[base + 4] = ce;  // W
      s.cofum[base + 2] = cn;  // N
      double sum = ce + ce + cn;
      if (j > 0) {
        const double cs = 1.0 + 0.1 * j;
        s.cofum[base + 6] = cs;  // S (interior)
        sum += cs;
      }
      s.cofum[base + 8] = -sum - 1.5;  // center, strictly dominant
    }
  }
  phi_out->assign(static_cast<std::size_t>(nmlon) * nmlat0, 0.0);
  for (int j = 0; j < nmlat0; ++j)
    for (int i = 0; i < nmlon; ++i)
      (*phi_out)[static_cast<std::size_t>(j) * nmlon + i] = zonal(j);
  FillRhsFromPhi(s, *phi_out, s.rhs);
  for (int i = 0; i < nmlon; ++i) s.pole_phi[i] = zonal(nmlat0 - 1);
  return s;
}

}  // namespace

// MMS: solved phi must recover the known field pointwise (relative to roundoff).
class PotentialMmsTest : public ::testing::TestWithParam<std::pair<int, int>> {};

TEST_P(PotentialMmsTest, RecoversManufacturedSolution) {
  const auto [nmlon, nmlat0] = GetParam();
  const tiegcm::PotentialSystem s = MakeMmsSystem(nmlon, nmlat0);
  const std::vector<double> known = MakeKnownField(nmlon, nmlat0);

  auto sol = tiegcm::PotentialSolver::Solve(s);
  ASSERT_TRUE(sol.has_value()) << sol.error();

  double maxabs = 0.0, phimax = 0.0;
  for (std::size_t k = 0; k < known.size(); ++k) {
    maxabs = std::max(maxabs, std::fabs(sol->phi[k] - known[k]));
    phimax = std::max(phimax, std::fabs(known[k]));
  }
  EXPECT_LT(maxabs / phimax, 1e-9)
      << std::format("MMS 恢复失败：max|Δφ|={:.3e} ({}x{})", maxabs, nmlon,
                     nmlat0);
}

TEST_P(PotentialMmsTest, AppliesNorthPoleDirichletExactly) {
  const auto [nmlon, nmlat0] = GetParam();
  const tiegcm::PotentialSystem s = MakeMmsSystem(nmlon, nmlat0);

  auto sol = tiegcm::PotentialSolver::Solve(s);
  ASSERT_TRUE(sol.has_value()) << sol.error();

  for (int i = 0; i < nmlon; ++i) {
    const double pole =
        sol->phi[static_cast<std::size_t>(nmlat0 - 1) * nmlon + i];
    EXPECT_NEAR(pole, s.pole_phi[i], 1e-9 * std::max(1.0, std::fabs(pole)))
        << "北极 Dirichlet 未精确施加 @i=" << i;
  }
}

TEST_P(PotentialMmsTest, PhiFullMirrorsNorthSouth) {
  const auto [nmlon, nmlat0] = GetParam();
  const tiegcm::PotentialSystem s = MakeMmsSystem(nmlon, nmlat0);

  auto sol = tiegcm::PotentialSolver::Solve(s);
  ASSERT_TRUE(sol.has_value()) << sol.error();

  const int nmlat = 2 * nmlat0 - 1, eq = nmlat0 - 1;
  ASSERT_EQ(sol->phi_full.size(), static_cast<std::size_t>(nmlon) * nmlat)
      << "phi_full 尺寸应为 nmlon*nmlat";
  for (int j0 = 0; j0 < nmlat0; ++j0) {
    for (int i = 0; i < nmlon; ++i) {
      const double v = sol->phi[static_cast<std::size_t>(j0) * nmlon + i];
      const double nh =
          sol->phi_full[static_cast<std::size_t>(eq + j0) * nmlon + i];
      const double sh =
          sol->phi_full[static_cast<std::size_t>(eq - j0) * nmlon + i];
      ASSERT_EQ(nh, v) << "phi_full 镜像不一致 @i=" << i << ",j0=" << j0;
      EXPECT_EQ(sh, v) << "phi_full 镜像不一致 @i=" << i << ",j0=" << j0;
    }
  }
}

INSTANTIATE_TEST_SUITE_P(Grids, PotentialMmsTest,
                         ::testing::Values(std::pair{8, 5}, std::pair{16, 9},
                                           std::pair{80, 49}));

// Zonal problem: rhs/stencil independent of longitude -> solution must be independent of longitude (verifies periodic wrap consistency).
TEST(PotentialZonal, SolutionIsIndependentOfLongitude) {
  const int nmlon = 80, nmlat0 = 49;
  std::vector<double> zonal_field;
  const tiegcm::PotentialSystem s = MakeZonalSystem(nmlon, nmlat0, &zonal_field);

  auto sol = tiegcm::PotentialSolver::Solve(s);
  ASSERT_TRUE(sol.has_value()) << sol.error();

  double spread = 0.0;
  for (int j = 0; j < nmlat0; ++j) {
    const double ref = sol->phi[static_cast<std::size_t>(j) * nmlon];
    for (int i = 1; i < nmlon; ++i) {
      spread = std::max(
          spread,
          std::fabs(sol->phi[static_cast<std::size_t>(j) * nmlon + i] - ref));
    }
  }
  EXPECT_LT(spread, 1e-9) << std::format("带状解应经度无关，最大经向差 {:.3e}",
                                        spread);

  double maxabs = 0.0;
  for (std::size_t k = 0; k < zonal_field.size(); ++k) {
    maxabs = std::max(maxabs, std::fabs(sol->phi[k] - zonal_field[k]));
  }
  EXPECT_LT(maxabs, 1e-9)
      << std::format("带状 MMS 恢复失败 max|Δφ|={:.3e}", maxabs);
}

// Physical sanity: rhs=0, 5-point symmetric Laplacian (S folded into N at equator), dipole-like north-pole Dirichlet;
// solution must be finite, non-trivial, and bounded by north-pole boundary values (discrete maximum principle for M-matrices).
TEST(PotentialMaxPrinciple, SolutionBoundedByNorthBoundaryValues) {
  const int nmlon = 80, nmlat0 = 49;
  tiegcm::PotentialSystem s;
  s.nmlon = nmlon;
  s.nmlat0 = nmlat0;
  s.cofum.assign(static_cast<std::size_t>(nmlon) * nmlat0 * 9, 0.0);
  s.rhs.assign(static_cast<std::size_t>(nmlon) * nmlat0, 0.0);  // rhs=0
  s.pole_phi.resize(nmlon);

  for (int j = 0; j < nmlat0; ++j) {
    for (int i = 0; i < nmlon; ++i) {
      const std::size_t base = (static_cast<std::size_t>(j) * nmlon + i) * 9;
      if (j == nmlat0 - 1) {
        s.cofum[base + 8] = 1.0;
        continue;
      }
      double sum = 0.0;
      s.cofum[base + 0] = 1.0;
      sum += 1.0;  // E
      s.cofum[base + 4] = 1.0;
      sum += 1.0;  // W
      if (j == 0) {
        s.cofum[base + 2] = 2.0;
        sum += 2.0;
      } else {  // equator: fold N into S
        s.cofum[base + 2] = 1.0;
        sum += 1.0;
        s.cofum[base + 6] = 1.0;
        sum += 1.0;
      }  // interior: N, S
      s.cofum[base + 8] = -sum;  // center
    }
  }
  double pmin = 1e300, pmax = -1e300;
  for (int i = 0; i < nmlon; ++i) {
    const double x = 2.0 * kPi * i / nmlon;
    s.pole_phi[i] = 40.0 * std::cos(x) + 10.0;  // dipole-like, range [-30, 50]
    pmin = std::min(pmin, s.pole_phi[i]);
    pmax = std::max(pmax, s.pole_phi[i]);
  }

  auto sol = tiegcm::PotentialSolver::Solve(s);
  ASSERT_TRUE(sol.has_value()) << sol.error();

  double vmin = 1e300, vmax = -1e300;
  for (const double v : sol->phi) {
    ASSERT_TRUE(std::isfinite(v)) << "解出现非有限值";
    vmin = std::min(vmin, v);
    vmax = std::max(vmax, v);
  }
  const double tol = 1e-6 * std::max(1.0, pmax - pmin);
  EXPECT_GE(vmin, pmin - tol);
  EXPECT_LE(vmax, pmax + tol)
      << std::format("解 [{:.3f},{:.3f}] 超出北极边界 [{:.3f},{:.3f}]", vmin,
                     vmax, pmin, pmax);
  EXPECT_GE(vmax - vmin, 1.0) << "解过于平坦，非平凡性不足";
}
