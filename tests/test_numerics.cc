#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <initializer_list>
#include <span>
#include <vector>

#include "block_tridiagonal.h"
#include "interp.h"
#include "inverse.h"
#include "quartic.h"
#include "tridiagonal.h"

namespace {

constexpr double kTolerance = 1e-12;

int Index(int k, int i, int lev0, int nlev, int lon0) {
  return (k - lev0) + nlev * (i - lon0);
}

// Maximum relative tridiagonal residual |A*x - f|; uses x=0 outside boundaries.
double RelativeResidual(const std::vector<double>& a,
                        const std::vector<double>& b,
                        const std::vector<double>& c,
                        const std::vector<double>& f,
                        const std::vector<double>& x, int k, int i, int lev0,
                        int lev1, int nlev, int lon0) {
  const int at = Index(k, i, lev0, nlev, lon0);
  const double x_prev =
      k == lev0
          ? 0.0
          : x[static_cast<std::size_t>(Index(k - 1, i, lev0, nlev, lon0))];
  const double x_next =
      k == lev1
          ? 0.0
          : x[static_cast<std::size_t>(Index(k + 1, i, lev0, nlev, lon0))];
  const double residual =
      a[static_cast<std::size_t>(at)] * x_prev +
      b[static_cast<std::size_t>(at)] * x[static_cast<std::size_t>(at)] +
      c[static_cast<std::size_t>(at)] * x_next -
      f[static_cast<std::size_t>(at)];
  return std::abs(residual) /
         std::max(std::abs(f[static_cast<std::size_t>(at)]), 1.0);
}

double MaxIdentityError(const Eigen::Matrix<double, 3, 3>& a) {
  const Eigen::Matrix<double, 3, 3> inverse = tiegcm::Inverse3(a);
  const Eigen::Matrix<double, 3, 3> product = a * inverse;
  return (product - Eigen::Matrix<double, 3, 3>::Identity())
      .cwiseAbs()
      .maxCoeff();
}

double MaxEigenDifference(const Eigen::Matrix<double, 3, 3>& a) {
  const Eigen::Matrix<double, 3, 3> analytic = tiegcm::Inverse3(a);
  const Eigen::Matrix<double, 3, 3> library = a.inverse();
  return (analytic - library).cwiseAbs().maxCoeff();
}

// ---- Oracles for vquart -----------------------------------------------------
//
// vquart convention: a4*x^4 + 4*a3*x^3 + 6*a2*x^2 + 4*a1*x + a0 = 0. Three
// independent paths: (1) build coefficients from known roots via term-by-term
// polynomial multiplication; (2) evaluate Horner residual on standard
// coefficients; (3) Eigen companion-matrix eigenvalues (an independent
// root-finder). (1) supplies values; (2) and (3) cross-check.
struct Quartic {
  double a0, a1, a2, a3, a4;
};

Quartic QuarticFromRoots(double leading, std::initializer_list<double> roots) {
  std::vector<double> poly = {leading};  // Descending powers {c4,c3,c2,c1,c0}
  for (const double r : roots) {
    std::vector<double> next(poly.size() + 1, 0.0);
    for (std::size_t d = 0; d < poly.size(); ++d) {
      next[d] += poly[d];          // multiply by x
      next[d + 1] -= r * poly[d];  // multiply by -r
    }
    poly = next;
  }
  return {poly[4], poly[3] / 4.0, poly[2] / 6.0, poly[1] / 4.0, poly[0]};
}

double EvaluateQuartic(const Quartic& q, double x) {
  return (((q.a4 * x + 4.0 * q.a3) * x + 6.0 * q.a2) * x + 4.0 * q.a1) * x +
         q.a0;
}

// Residual denominator: sum of absolute values of terms in |p| at x (larger
// than |p| under cancellation, which is what we want).
double QuarticScale(const Quartic& q, double x) {
  const double ax = std::abs(x);
  return std::abs(q.a4) * ax * ax * ax * ax +
         4.0 * std::abs(q.a3) * ax * ax * ax + 6.0 * std::abs(q.a2) * ax * ax +
         4.0 * std::abs(q.a1) * ax + std::abs(q.a0);
}

// Eigenvalues of the companion matrix = roots. Pick the unique positive real root
// among those with near-zero imaginary part.
double PositiveRootByCompanion(const Quartic& q) {
  const double c3 = 4.0 * q.a3 / q.a4;
  const double c2 = 6.0 * q.a2 / q.a4;
  const double c1 = 4.0 * q.a1 / q.a4;
  const double c0 = q.a0 / q.a4;
  Eigen::Matrix<double, 4, 4> companion = Eigen::Matrix<double, 4, 4>::Zero();
  companion.row(0) << -c3, -c2, -c1, -c0;
  companion(1, 0) = 1.0;
  companion(2, 1) = 1.0;
  companion(3, 2) = 1.0;
  const Eigen::EigenSolver<Eigen::Matrix<double, 4, 4>> solver(companion);
  double best = -1.0;
  double best_imag = 1.0;
  for (int n = 0; n < 4; ++n) {
    const std::complex<double> value = solver.eigenvalues()[n];
    const double scale = std::max(std::abs(value.real()), 1.0);
    if (std::abs(value.imag()) / scale < 1.0e-8 && value.real() > 0.0) {
      if (best_imag > 1.0e-8 || value.real() > best) {
        best = value.real();
        best_imag = std::abs(value.imag()) / scale;
      }
    }
  }
  return best;
}

}  // namespace

// Hand-solved 4x4 tridiagonal system; solution should be 1..4.
TEST(Tridiagonal, SolvesHandMadeSystem) {
  constexpr int kLev0 = 1;
  constexpr int kLev1 = 4;
  constexpr int kLon = 3;
  constexpr int kNlev = 4;
  const double want[] = {1.0, 2.0, 3.0, 4.0};
  std::vector<double> a(kNlev, 0.0), b(kNlev, 0.0), c(kNlev, 0.0),
      f(kNlev, 0.0), x(kNlev, -999.0);
  a[1] = a[2] = a[3] = 1.0;
  b[0] = 2.0;
  b[1] = b[2] = 3.0;
  b[3] = 2.0;
  c[0] = c[1] = c[2] = 1.0;
  f[0] = 4.0;
  f[1] = 10.0;
  f[2] = 15.0;
  f[3] = 11.0;

  tiegcm::SolveTridiagonal(a, b, c, f, x, kLev0, kLev1, kLev0, kLev1, kLon,
                           kLon, 10);

  for (int k = 0; k < kNlev; ++k) {
    EXPECT_NEAR(x[static_cast<std::size_t>(k)], want[k], kTolerance)
        << "手算三对角与预期不同 @k=" << k;
  }
}

// Method of manufactured solutions (MMS): 57x148 system must recover to 1e-12,
// and longitude ghost points must remain untouched.
TEST(Tridiagonal, ManufacturedSolutionResidualAndGhostUntouched) {
  constexpr int kLev0 = 1;
  constexpr int kLev1 = 57;
  constexpr int kLon0 = 1;
  constexpr int kLon1 = 148;
  constexpr int kNlev = 57;
  constexpr int kNlon = 148;
  const int count = kNlev * kNlon;
  std::vector<double> a(static_cast<std::size_t>(count), 0.0);
  std::vector<double> b(static_cast<std::size_t>(count), 4.0);
  std::vector<double> c(static_cast<std::size_t>(count), 0.0);
  std::vector<double> f(static_cast<std::size_t>(count), 0.0);
  std::vector<double> truth(static_cast<std::size_t>(count), 0.0);
  std::vector<double> x(static_cast<std::size_t>(count), -999.0);

  for (int i = 3; i <= 146; ++i) {
    for (int k = kLev0; k <= kLev1; ++k) {
      const int at = Index(k, i, kLev0, kNlev, kLon0);
      truth[static_cast<std::size_t>(at)] = 0.01 * k + 0.001 * i;
    }
  }
  for (int i = 3; i <= 146; ++i) {
    for (int k = kLev0; k <= kLev1; ++k) {
      const int at = Index(k, i, kLev0, kNlev, kLon0);
      const double x_here = truth[static_cast<std::size_t>(at)];
      const double x_prev = k == kLev0 ? 0.0
                                       : truth[static_cast<std::size_t>(Index(
                                             k - 1, i, kLev0, kNlev, kLon0))];
      const double x_next = k == kLev1 ? 0.0
                                       : truth[static_cast<std::size_t>(Index(
                                             k + 1, i, kLev0, kNlev, kLon0))];
      if (k > kLev0) a[static_cast<std::size_t>(at)] = 0.25;
      if (k < kLev1) c[static_cast<std::size_t>(at)] = 0.3;
      f[static_cast<std::size_t>(at)] =
          a[static_cast<std::size_t>(at)] * x_prev +
          b[static_cast<std::size_t>(at)] * x_here +
          c[static_cast<std::size_t>(at)] * x_next;
    }
  }

  tiegcm::SolveTridiagonal(a, b, c, f, x, kLev0, kLev1, kLev0, kLev1, kLon0,
                           kLon1, kLon1);

  double worst_residual = 0.0;
  for (int i = kLon0; i <= kLon1; ++i) {
    const bool interior = i >= 3 && i <= 146;
    for (int k = kLev0; k <= kLev1; ++k) {
      const int at = Index(k, i, kLev0, kNlev, kLon0);
      if (!interior) {
        // Ghost longitude columns are outside the solve range and must keep
        // their uninitialized sentinel value.
        EXPECT_EQ(x[static_cast<std::size_t>(at)], -999.0)
            << "经度虚点上的解被改写 @i=" << i << " k=" << k;
        continue;
      }
      worst_residual = std::max(
          worst_residual,
          RelativeResidual(a, b, c, f, x, k, i, kLev0, kLev1, kNlev, kLon0));
    }
  }
  EXPECT_LT(worst_residual, kTolerance)
      << "三对角残差超过 1e-12，最大相对残差 " << worst_residual;
}

TEST(Inverse3, ReproducesIdentity) {
  Eigen::Matrix<double, 3, 3> dominant;
  dominant << 4.0, 0.2, 0.1, 0.3, 5.0, 0.2, 0.1, 0.4, 6.0;
  Eigen::Matrix<double, 3, 3> off_dominant;
  off_dominant << 1.0, 2.0, 3.0, 0.0, 1.0, 4.0, 5.0, 6.0, 0.0;

  EXPECT_LT(MaxIdentityError(dominant), kTolerance);
  EXPECT_LT(MaxIdentityError(off_dominant), kTolerance)
      << "3x3 求逆在非对角占优矩阵上残差过大";
}

TEST(Inverse3, MatchesEigenInverse) {
  Eigen::Matrix<double, 3, 3> dominant;
  dominant << 4.0, 0.2, 0.1, 0.3, 5.0, 0.2, 0.1, 0.4, 6.0;
  Eigen::Matrix<double, 3, 3> off_dominant;
  off_dominant << 1.0, 2.0, 3.0, 0.0, 1.0, 4.0, 5.0, 6.0, 0.0;

  const double gap =
      std::max(MaxEigenDifference(dominant), MaxEigenDifference(off_dominant));
  EXPECT_LT(gap, 1e-12) << "解析式与 Eigen::inverse 最大差 " << gap;
}

TEST(BlockTridiagonal, RecoversAKnownTwoLevelSystem) {
  constexpr int kLev0 = 1;
  constexpr int kLev1 = 3;
  constexpr int kLon0 = 4;
  constexpr int kLon1 = 4;
  constexpr int kNlev = 2;
  std::vector<tiegcm::Block2> a(kNlev), b(kNlev), c(kNlev);
  std::vector<tiegcm::Rhs2> f(kNlev), x(kNlev);
  b[0].a[0][0] = 1;
  b[0].a[1][1] = 1;
  c[0].a[0][0] = 0.5;
  c[0].a[1][1] = 0.5;
  f[0].v[0] = 1;
  a[1].a[0][0] = 0.25;
  a[1].a[1][1] = 0.25;
  b[1].a[0][0] = 1;
  b[1].a[1][1] = 1;
  f[1].v[1] = 1;
  tiegcm::SolveBlockTridiagonal(a, b, c, f, x, kLev0, kLev1, kLon0, kLon1, 20);
  EXPECT_NEAR(x[0].v[0], 8.0 / 7.0, 1e-12);
  EXPECT_NEAR(x[0].v[1], -4.0 / 7.0, 1e-12);
  EXPECT_NEAR(x[1].v[0], -2.0 / 7.0, 1e-12);
  EXPECT_NEAR(x[1].v[1], 8.0 / 7.0, 1e-12);

  tiegcm::Block2 single_b;
  single_b.a[0][0] = 4;
  single_b.a[0][1] = 1;
  single_b.a[1][0] = 1;
  single_b.a[1][1] = 4;
  tiegcm::Rhs2 single_f;
  single_f.v[0] = 5;
  single_f.v[1] = 6;
  tiegcm::Rhs2 single_x;
  tiegcm::SolveBlockTridiagonal(std::span<const tiegcm::Block2>(&single_b, 1),
                                std::span<const tiegcm::Block2>(&single_b, 1),
                                std::span<const tiegcm::Block2>(&single_b, 1),
                                std::span<const tiegcm::Rhs2>(&single_f, 1),
                                std::span<tiegcm::Rhs2>(&single_x, 1), 1, 2, 4,
                                4, 20);
  EXPECT_NEAR(single_x.v[0], 14.0 / 15.0, 1e-12);
  EXPECT_NEAR(single_x.v[1], 19.0 / 15.0, 1e-12);
}

// ---- vquart (elden.F:246-330) -----------------------------------------------
//
// One test per case: construct coefficients from roots, run kernel, and
// cross-check with three independent paths—known positive root (by
// construction), Horner residual, and Eigen companion-matrix eigenvalues (an
// independent root-finder).
void ExpectPositiveRootRecovered(double leading,
                                 std::initializer_list<double> roots,
                                 double want) {
  const Quartic q = QuarticFromRoots(leading, roots);
  const double got = tiegcm::QuarticPositiveRoot(q.a0, q.a1, q.a2, q.a3, q.a4);
  const double scale = std::max(std::abs(want), 1.0);
  EXPECT_NEAR(got, want, 1.0e-9 * scale) << "want " << want << " got " << got;
  EXPECT_LT(std::abs(EvaluateQuartic(q, got)) / QuarticScale(q, got), 1.0e-12)
      << "残差在 " << got;
  const double companion = PositiveRootByCompanion(q);
  EXPECT_NEAR(got, companion, 1.0e-6 * scale)
      << "与伴随矩阵特征值不符： " << got << " vs " << companion;
}

TEST(Quartic, WellSeparatedSinglePositiveRoot) {
  ExpectPositiveRootRecovered(1.0, {3.0, -1.0, -2.0, -4.0}, 3.0);
  ExpectPositiveRootRecovered(2.0, {0.5, -2.0, -3.0, -5.0}, 0.5);
  ExpectPositiveRootRecovered(1.0e3, {250.0, -1.0, -3.0, -7.0}, 250.0);
  // Electron-density scale: root 1e8, negative roots from chemical loss terms.
  ExpectPositiveRootRecovered(1.0, {1.0e8, -25.0, -30.0, -40.0}, 1.0e8);
  ExpectPositiveRootRecovered(1.0, {1.0e2, -1.0e2, -1.5e2, -5.0e1}, 1.0e2);
  // Must also hold when leading coefficient != 1 (in elden, a4=ra1*ra2*ra3 is small).
  ExpectPositiveRootRecovered(3.7e-20, {1.0e6, -1.0e2, -2.0e2, -3.0e2}, 1.0e6);
}

// Double positive root: all four roots remain real with only one positive
// value, testing the edge of vquart's assumption.
TEST(Quartic, RepeatedPositiveRoot) {
  ExpectPositiveRootRecovered(1.0, {2.0, 2.0, -1.0, -3.0}, 2.0);
}

// Branch coverage guard: the cases above must exercise both complex cube-root
// branches—otherwise matching values could simply mean never hitting negative
// real base / negative discriminant. ch/cg formulas are duplicated here solely
// for classification, not verification.
TEST(Quartic, CaseSetCoversBothResolventSigns) {
  const Quartic cases[] = {
      QuarticFromRoots(1.0, {3.0, -1.0, -2.0, -4.0}),
      QuarticFromRoots(2.0, {0.5, -2.0, -3.0, -5.0}),
      QuarticFromRoots(1.0e3, {250.0, -1.0, -3.0, -7.0}),
      QuarticFromRoots(1.0, {1.0e8, -25.0, -30.0, -40.0}),
      QuarticFromRoots(1.0, {1.0e2, -1.0e2, -1.5e2, -5.0e1}),
      QuarticFromRoots(1.0, {2.0, 2.0, -1.0, -3.0}),
  };
  int negative = 0;
  int negative_base = 0;
  for (const Quartic& q : cases) {
    const double ch =
        -(q.a4 * q.a0 - 4.0 * q.a3 * q.a1 + 3.0 * q.a2 * q.a2) / 12.0;
    const double cg = (q.a4 * (q.a2 * q.a0 - q.a1 * q.a1) -
                       q.a3 * (q.a3 * q.a0 - q.a1 * q.a2) +
                       q.a2 * (q.a3 * q.a1 - q.a2 * q.a2)) /
                      4.0;
    if (cg * cg + 4.0 * ch * ch * ch < 0.0) ++negative;
    // When discriminant >= 0, sqrt is real; base 0.5*(cg+sqrt) on the negative
    // real axis hits the other branch.
    if (cg * cg + 4.0 * ch * ch * ch >= 0.0 &&
        0.5 * (cg + std::sqrt(cg * cg + 4.0 * ch * ch * ch)) < 0.0) {
      ++negative_base;
    }
  }
  EXPECT_GT(negative, 0) << "没有一个 case 走到 cg^2+4ch^3<0 的复数分支";
  EXPECT_GT(negative_base, 0) << "没有一个 case 把立方根的底数送到负实轴";
}

// interp1d (interp.F90:58-92). Both xfac in newton.F and ar_glbm in comp_ar.F
// rely on it, and both tables cover only a small slice of the grid—so "what
// happens out of bounds" is what actually needs testing here: Fortran's comment
// says "linear extrapolation", yet it **clamps to the first/last segment** and
// evaluates along that line (i0<=0 -> (1,2), i1>=nxp+1 -> (nxp-1,nxp)).
// Switching to nearest-neighbor, quadratic extrapolation, or no clamping would
// alter the endpoints while leaving all interior nodes unchanged.
TEST(Interp1d, LinearInsideClampedOutside) {
  const std::vector<double> xp{0.0, 1.0, 2.0};
  const std::vector<double> fp{1.0, 2.0, 4.0};
  const std::vector<double> x{-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0};
  const std::vector<double> out = tiegcm::Interp1d(x, xp, fp);
  ASSERT_EQ(out.size(), x.size());
  // Exact values at nodes (first and last cells exercise both out-of-bounds branches in find()).
  EXPECT_NEAR(out[1], 1.0, 1.0e-12);
  EXPECT_NEAR(out[3], 2.0, 1.0e-12);
  EXPECT_NEAR(out[5], 4.0, 1.0e-12) << "顶层节点被夹错了段";
  // Linear inside segments: midpoints 1.5 and 3.0.
  EXPECT_NEAR(out[2], 1.5, 1.0e-12);
  EXPECT_NEAR(out[4], 3.0, 1.0e-12);
  // Below: extrapolate along first segment (slope 1) -> 0; above: along last segment (slope 2) -> 6.
  EXPECT_NEAR(out[0], 0.0, 1.0e-12) << "下方不是第一段的直线";
  EXPECT_NEAR(out[6], 6.0, 1.0e-12) << "上方不是最后一段的直线";
}

// interp2d (interp.F90:40-56): interpolate along latitude for each source
// longitude first, then along longitude for each target latitude. Out-of-bounds
// follows interp1d segment clamping, not nearest-neighbor.
TEST(Interp2d, SeparableLinearAndClamped) {
  const std::vector<double> xp{0.0, 10.0, 20.0};
  const std::vector<double> yp{0.0, 10.0};
  std::vector<double> fp(xp.size() * yp.size());
  for (std::size_t j = 0; j < yp.size(); ++j) {
    for (std::size_t i = 0; i < xp.size(); ++i) {
      fp[i + xp.size() * j] = xp[i] + 2.0 * yp[j];
    }
  }
  const std::vector<double> x{5.0, 10.0, -10.0};
  const std::vector<double> y{5.0, 20.0};
  const std::vector<double> out = tiegcm::Interp2d(x, y, xp, yp, fp);
  ASSERT_EQ(out.size(), x.size() * y.size());
  EXPECT_NEAR(out[0 + 0], 5.0 + 10.0, 1.0e-12);
  EXPECT_NEAR(out[1 + 0], 10.0 + 10.0, 1.0e-12);
  // Longitude falls outside first segment: extrapolate with slope 1; latitude 5 is in bounds.
  EXPECT_NEAR(out[2 + 0], -10.0 + 10.0, 1.0e-12);
  // Latitude 20 exceeds [0,10]: extrapolate along last segment (slope 2) to 40, then add longitude.
  EXPECT_NEAR(out[0 + x.size()], 5.0 + 40.0, 1.0e-12);
  EXPECT_NEAR(out[1 + x.size()], 10.0 + 40.0, 1.0e-12);
}
