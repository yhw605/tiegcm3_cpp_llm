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

// 三对角残差 |A·x - f| 的最大相对值，边界外用 x=0。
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

// ---- vquart 的预言工具 -----------------------------------------------------
//
// vquart 的约定是 a4*x^4 + 4*a3*x^3 + 6*a2*x^2 + 4*a1*x + a0 = 0。三条互相独立
// 的路径：①由已知的根做逐项多项式乘法得到系数；②Horner 在标准系数上求残差；
// ③Eigen 的伴随矩阵特征值（另一个完全独立的求根法）。①给值、②③给校验。
struct Quartic {
  double a0, a1, a2, a3, a4;
};

Quartic QuarticFromRoots(double leading, std::initializer_list<double> roots) {
  std::vector<double> poly = {leading};  // 降幂 {c4,c3,c2,c1,c0}
  for (const double r : roots) {
    std::vector<double> next(poly.size() + 1, 0.0);
    for (std::size_t d = 0; d < poly.size(); ++d) {
      next[d] += poly[d];          // 乘 x
      next[d + 1] -= r * poly[d];  // 乘 -r
    }
    poly = next;
  }
  return {poly[4], poly[3] / 4.0, poly[2] / 6.0, poly[1] / 4.0, poly[0]};
}

double EvaluateQuartic(const Quartic& q, double x) {
  return (((q.a4 * x + 4.0 * q.a3) * x + 6.0 * q.a2) * x + 4.0 * q.a1) * x +
         q.a0;
}

// 残差的分母：|p| 各项在该点的绝对值之和（相消时它比 |p| 大，正是我们要的）。
double QuarticScale(const Quartic& q, double x) {
  const double ax = std::abs(x);
  return std::abs(q.a4) * ax * ax * ax * ax +
         4.0 * std::abs(q.a3) * ax * ax * ax + 6.0 * std::abs(q.a2) * ax * ax +
         4.0 * std::abs(q.a1) * ax + std::abs(q.a0);
}

// 伴随矩阵的特征值 = 根。取虚部近零里唯一的正实根。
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

// 手算的 4x4 三对角系统，解应为 1..4。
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

// 制造解（MMS）：57x148 系统应恢复到 1e-12，且经度虚点不被改写。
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
        // 虚经度列不在求解范围内，必须保持未初始化哨兵值。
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

// ---- vquart（elden.F:246-330）-----------------------------------------------
//
// 一个 case 一次判定：由根构造系数，跑内核，再用三条独立路径制衡——已知的正根
// （构造时就有）、Horner 残差、以及 Eigen 伴随矩阵特征值（另一个求根法）。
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
  // 电子密度的量级：根 1e8、其余是化学损失项对应的负根。
  ExpectPositiveRootRecovered(1.0, {1.0e8, -25.0, -30.0, -40.0}, 1.0e8);
  ExpectPositiveRootRecovered(1.0, {1.0e2, -1.0e2, -1.5e2, -5.0e1}, 1.0e2);
  // 首项系数不为 1 时（elden 里 a4=ra1*ra2*ra3，是个小量）也要成立。
  ExpectPositiveRootRecovered(3.7e-20, {1.0e6, -1.0e2, -2.0e2, -3.0e2}, 1.0e6);
}

// 二重正根：四个根仍全实、仍只有一个为正，是 vquart 假定边缘上的例子。
TEST(Quartic, RepeatedPositiveRoot) {
  ExpectPositiveRootRecovered(1.0, {2.0, 2.0, -1.0, -3.0}, 2.0);
}

// 分支覆盖守卫：上面那批 case 必须真的同时走过复数立方根的两个分支——否则
// 「值对得上」可能只是因为从没碰到负实底 / 负判别式那一路。ch/cg 的式子在这里
// 重写一遍，只用于分类，不参与判定。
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
    // 判别式非负时 sqrt 是实数，底数 0.5*(cg+sqrt) 落在负实轴上就是另一支。
    if (cg * cg + 4.0 * ch * ch * ch >= 0.0 &&
        0.5 * (cg + std::sqrt(cg * cg + 4.0 * ch * ch * ch)) < 0.0) {
      ++negative_base;
    }
  }
  EXPECT_GT(negative, 0) << "没有一个 case 走到 cg^2+4ch^3<0 的复数分支";
  EXPECT_GT(negative_base, 0) << "没有一个 case 把立方根的底数送到负实轴";
}

// interp1d（interp.F90:58-92）。newton.F 的 xfac 与 comp_ar.F 的 ar_glbm 都靠它，
// 而两处的表都只覆盖网格的一小段——所以「越界怎么办」才是这里真正要判的东西：
// Fortran 的注释写着 linear extrapolation，做的却是**夹到第一/最后一段**再沿那段
// 取直线（i0<=0→(1,2)，i1>=nxp+1→(nxp-1,nxp)）。换成最近邻、换成二次外插、或者
// 干脆不夹，都会在两端给出不同的数，而中间的节点值一处都不会变。
TEST(Interp1d, LinearInsideClampedOutside) {
  const std::vector<double> xp{0.0, 1.0, 2.0};
  const std::vector<double> fp{1.0, 2.0, 4.0};
  const std::vector<double> x{-1.0, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0};
  const std::vector<double> out = tiegcm::Interp1d(x, xp, fp);
  ASSERT_EQ(out.size(), x.size());
  // 节点上取自己的值（第一格与最后一格分别要走进 find() 的两个越界分支）。
  EXPECT_NEAR(out[1], 1.0, 1.0e-12);
  EXPECT_NEAR(out[3], 2.0, 1.0e-12);
  EXPECT_NEAR(out[5], 4.0, 1.0e-12) << "顶层节点被夹错了段";
  // 段内是线性：中点 1.5 与 3.0。
  EXPECT_NEAR(out[2], 1.5, 1.0e-12);
  EXPECT_NEAR(out[4], 3.0, 1.0e-12);
  // 下方沿第一段外插（斜率 1）→ 0；上方沿最后一段外插（斜率 2）→ 6。
  EXPECT_NEAR(out[0], 0.0, 1.0e-12) << "下方不是第一段的直线";
  EXPECT_NEAR(out[6], 6.0, 1.0e-12) << "上方不是最后一段的直线";
}

// interp2d（interp.F90:40-56）：先对每一条源经度做纬度插值，再对每一条目标纬度做
// 经度插值。越界仍走 interp1d 的夹段，不是最近邻。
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
  // 经度落到第一段之外，沿斜率 1 外插；纬度 5 仍在段内。
  EXPECT_NEAR(out[2 + 0], -10.0 + 10.0, 1.0e-12);
  // 纬度 20 超出 [0,10]，沿最后一段（斜率 2）外插到 40，再加经度。
  EXPECT_NEAR(out[0 + x.size()], 5.0 + 40.0, 1.0e-12);
  EXPECT_NEAR(out[1 + x.size()], 10.0 + 40.0, 1.0e-12);
}
