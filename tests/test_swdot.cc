// divrg + swdot + filter_w 的检验（WP2c）。
//
// 几条断言各管一件事，合起来覆盖 doc-20 §7 对 WP2 的要求：
//   * Divergence 与 divrg.F 的自足参考拷贝逐位比对（含全局东西端周期列被清零、
//     以及 divrg.F:53 那个「只写到 lev1-1」的层范围）。
//   * 散度随层变化时 swdot 的自顶向下递推有闭式解，用它钉住 expzmid、dz、递推
//     方向与 w(lev1) = w_divrg(lev1-1) 这个种子。
//   * 零散度极限下 w 逐位为 0。
//   * filter_w 末尾的 wlimit = 0.007 钳制，以及 filter_uv 没有它。
//   * calc_wn 的关系 wn = 0.5*(omega_k + omega_{k+1})*scht_k。
//
// 整圈经度的环滤波在 dynamics 层是注入进来的（GlobalRingFilter），所以这里不碰
// MPI：单进程时那个回调就是 RingFilterAllLatitudes 本身，与真实编排层给的数值
// 等价。中纬度上 DerivedConstants::FilterChunks 返回 0，RingFilter 原样返回，
// 于是递推那两条看到的是未经滤波的结果。
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <memory>
#include <stdexcept>
#include <vector>

#include "constants.h"
#include "field.h"
#include "filter.h"
#include "grid.h"
#include "ringfilter.h"
#include "state.h"
#include "swdot.h"

extern "C" void divrg_ref(const double* un, const double* vc, double* w,
                          const int* lon0, const int* lon1, const int* lev0,
                          const int* lev1, const int* lat0, const int* lat,
                          const int* nlonp4, const int* nlontot,
                          const double* dlamda_2div3,
                          const double* dlamda_1div12, const double* dphi_2div3,
                          const double* dphi_1div12, const double* racs);

namespace {

constexpr double kPoison = -7.777e11;
// swdot.F:147 的 wlimit。
constexpr double kLimit = 0.007;

// 钳制那条用例的初始场：三层分别是正超限、负超限、不超限（符号随 i+j 交替，
// 免得整层同值时串层看不出来）。
double ClampSample(int k, int i, int j) {
  if (k == 1) {
    return 1.0;
  }
  if (k == 2) {
    return -1.0;
  }
  return 0.003 * ((i + j) % 2 == 0 ? 1.0 : -1.0);
}

// 与 test_ringfilter 同一档：5°×5° → nlat=36、nlon=72，cons.F:331-335 给
// nlat_filter=5，所以 lat 6..31 上 RingFilter 是恒等。
tiegcm::Grid CoarseGrid() {
  tiegcm::GridSpec spec;
  spec.dlat_deg = 5;
  spec.dlon_deg = 5;
  spec.dlev = 0.5;
  spec.zibot = -7;
  spec.zitop = 7;
  spec.nres_grid = 5;
  auto grid = tiegcm::Grid::FromSpec(spec);
  if (!grid) {
    throw std::runtime_error(grid.error());
  }
  return *grid;
}

class SwdotTest : public ::testing::Test {
 protected:
  void SetUp() override {
    grid_ = CoarseGrid();
    constants_ = std::make_unique<tiegcm::DerivedConstants>(grid_, 60, 0);
    state_ = std::make_unique<tiegcm::State>(grid_);
    ASSERT_EQ(grid_.Nlat(), 36);
    ASSERT_EQ(constants_->NlatFilter(), 5);
  }

  [[nodiscard]] const tiegcm::Grid& grid() const { return grid_; }
  [[nodiscard]] const tiegcm::DerivedConstants& constants() const {
    return *constants_;
  }
  [[nodiscard]] const tiegcm::State& state() const { return *state_; }
  [[nodiscard]] tiegcm::State& state() { return *state_; }
  [[nodiscard]] int Lev1() const { return grid_.Nlevp1(); }
  [[nodiscard]] int LonMax() const { return grid_.Nlonp4(); }
  [[nodiscard]] int Lat1() const { return grid_.Nlat(); }

  // 单进程下的整圈环滤波，与编排层注入的那个数值等价。
  [[nodiscard]] tiegcm::GlobalRingFilter LocalFilter() const {
    return [this](tiegcm::Field<3>* f, int order, tiegcm::RingFilterKind kind) {
      tiegcm::RingFilterAllLatitudes(*constants_, grid_, f, 1, Lev1(), 1,
                                     grid_.Nlat(), order, kind);
    };
  }

  // un 要有 ±2 的经度晕区，vc 还要 ±2 的纬度晕区，两者都是 Field<4>。
  void FillWinds(const std::function<double(int, int, int)>& un,
                 const std::function<double(int, int, int)>& vc,
                 int time_level) {
    for (int j = -1; j <= Lat1() + 2; ++j) {
      for (int i = -1; i <= LonMax() + 2; ++i) {
        for (int k = 1; k <= Lev1(); ++k) {
          state_->un(k, i, j, time_level) = un(k, i, j);
          state_->vc(k, i, j, time_level) = vc(k, i, j);
        }
      }
    }
  }

  void RunSwdot(int time_level, int output_level) {
    tiegcm::VerticalVelocity(*constants_, grid_, *state_, time_level,
                             output_level, 1, Lev1(), 1, LonMax(), 1, Lat1(),
                             LocalFilter(), state_.get());
  }

 private:
  tiegcm::Grid grid_;
  std::unique_ptr<tiegcm::DerivedConstants> constants_;
  std::unique_ptr<tiegcm::State> state_;
};

// divrg 与参考实现逐位比对。风场取多个经向/纬向波数的叠加并随层变化，四阶差分
// 的 ±1、±2 四个取值点因此各不相同。w 缓冲先灌毒值，连「只写到 lev1-1」这个
// 范围一起验：k = lev1 两边都必须仍是毒值。
TEST_F(SwdotTest, DivergenceMatchesFortranReference) {
  const int lev0 = 1;
  const int lev1 = Lev1();
  const int nlev = lev1 - lev0 + 1;
  const int lon0 = 1;
  const int lon1 = LonMax();
  const int lat0 = 1;
  const int lat1 = Lat1();
  const int nlontot = lon1 - lon0 + 5;
  const int time_level = 0;

  const double dlamda = constants().Dlamda();
  const double dphi = constants().Dphi();
  FillWinds(
      [&](int k, int i, int j) {
        return 1.0e4 * (1.0 + 0.3 * k) * std::cos(3.0 * i * dlamda) +
               5.0e3 * std::sin(i * dlamda + 0.1 * j) +
               7.0e2 * k * std::cos(7.0 * i * dlamda);
      },
      [&](int k, int i, int j) {
        return 2.0e4 * (1.0 + 0.2 * k) * std::sin(2.0 * j * dphi) *
                   std::cos(i * dlamda) -
               3.0e3 * std::cos(5.0 * j * dphi + 0.02 * k);
      },
      time_level);

  const std::size_t slots = static_cast<std::size_t>(nlev) * (lon1 - lon0 + 1);
  std::vector<double> mine(slots, kPoison);
  std::vector<double> theirs(slots, kPoison);

  const double dlamda_2div3 = constants().Dlamda2div3();
  const double dlamda_1div12 = constants().Dlamda1div12();
  const double dphi_2div3 = constants().Dphi2div3();
  const double dphi_1div12 = constants().Dphi1div12();

  for (int lat = lat0; lat <= lat1; ++lat) {
    std::fill(mine.begin(), mine.end(), kPoison);
    std::fill(theirs.begin(), theirs.end(), kPoison);

    tiegcm::Divergence(constants(), state(), time_level, lev0, lev1, lon0, lon1,
                       lat, lon1, mine.data());

    const double racs = constants().Racs(lat);
    divrg_ref(&state().un(lev0, lon0 - 2, lat0 - 2, time_level),
              &state().vc(lev0, lon0 - 2, lat0 - 2, time_level), theirs.data(),
              &lon0, &lon1, &lev0, &lev1, &lat0, &lat, &lon1, &nlontot,
              &dlamda_2div3, &dlamda_1div12, &dphi_2div3, &dphi_1div12, &racs);

    for (int i = lon0; i <= lon1; ++i) {
      for (int k = lev0; k <= lev1; ++k) {
        const std::size_t slot =
            static_cast<std::size_t>((k - lev0) + nlev * (i - lon0));
        ASSERT_EQ(mine[slot], theirs[slot])
            << "divrg 与参考不一致 @lat=" << lat << " i=" << i << " k=" << k;
      }
    }
  }

  // 周期列的清零单独验一次：上面那条是两边对照，一起错也看不出来。
  for (const int i : {1, 2, lon1 - 1, lon1}) {
    for (int k = lev0; k <= lev1; ++k) {
      EXPECT_EQ(mine[static_cast<std::size_t>((k - lev0) + nlev * (i - lon0))],
                0.0)
          << "周期列 i=" << i << " k=" << k << " 没被 divrg.F:41-49 清零";
    }
  }
  // 而最底那一层在内部列上根本没被写过。
  for (int i = 3; i <= lon1 - 2; ++i) {
    EXPECT_EQ(mine[static_cast<std::size_t>((lev1 - lev0) + nlev * (i - lon0))],
              kPoison)
        << "divrg.F:53 的循环到 lev1-1 为止，k=lev1 不该被写 @i=" << i;
  }
}

// 散度随层变化时 swdot 的递推仍有闭式解。un = a(k)*λ 让 divrg 的四阶经度差分
// 恰好等于 a(k)（线性函数的四阶中心差分是精确的），vc = 0，于是
// S(k) = a(k)*racs(lat)。递推 w(k) = r*w(k+1) + e*dz*S(k)（r = expzmid²）配合
// 种子 w(lev1) = S(lev1-1)，展开就是下面那个和式。
//
// a(k) 必须随层变，否则种子里的 lev1-1 与和式里的任何一项都区分不出来——
// S 均匀时把种子换成 S(lev0) 结果完全一样。
TEST_F(SwdotTest, RecursionFollowsClosedForm) {
  constexpr double kA = 3.0e3;
  const auto amp = [](int k) { return kA * (1.0 + 0.5 * k); };
  const int lev1 = Lev1();
  const double dlamda = constants().Dlamda();
  FillWinds([&](int k, int i, int) { return amp(k) * i * dlamda; },
            [](int, int, int) { return 0.0; },
            /*time_level=*/0);

  RunSwdot(/*time_level=*/0, /*output_level=*/1);

  const double e = constants().Expzmid();
  const double r = e * e;
  const double dz = constants().Dz();

  int checked = 0;
  for (int lat = 1; lat <= Lat1(); ++lat) {
    if (constants().FilterChunks(lat) != 0) {
      continue;  // 极区内 filter_w 会改写，闭式解不适用
    }
    const auto s = [&](int k) { return amp(k) * constants().Racs(lat); };
    const double s_top = s(lev1 - 1);
    ASSERT_LT(s_top, kLimit) << "散度太大，会被 wlimit 钳住，测不到递推";
    for (int i = 3; i <= LonMax() - 2; ++i) {
      for (int k = 1; k <= lev1; ++k) {
        double expected = std::pow(r, lev1 - k) * s_top;
        for (int m = k; m <= lev1 - 1; ++m) {
          expected += e * dz * std::pow(r, m - k) * s(m);
        }
        ASSERT_NEAR(state().omega(k, i, lat, 1), expected, 1.0e-12 * s_top)
            << "swdot 递推不对 @lat=" << lat << " i=" << i << " k=" << k;
        ++checked;
      }
    }
    for (const int i : {1, 2, LonMax() - 1, LonMax()}) {
      for (int k = 1; k <= lev1; ++k) {
        ASSERT_EQ(state().omega(k, i, lat, 1), 0.0)
            << "周期列被写出了非零 omega @lat=" << lat << " i=" << i
            << " k=" << k;
      }
    }
  }
  EXPECT_GT(checked, 0);
}

// 零散度极限：un 只随层变、vc 也只随层变，四个差分点两两相等，散度逐位为 0，
// 于是整条递推的每一项都是 0。风本身非零，所以这不是个空断言。
TEST_F(SwdotTest, NonDivergentWindGivesExactlyZeroOmega) {
  const int lev1 = Lev1();
  FillWinds([&](int k, int, int) { return 1.0e4 * (1.0 + 0.1 * k); },
            [&](int k, int, int) { return -3.0e3 * std::cos(0.5 * k); },
            /*time_level=*/0);

  RunSwdot(/*time_level=*/0, /*output_level=*/1);

  for (int lat = 1; lat <= Lat1(); ++lat) {
    for (int i = 1; i <= LonMax(); ++i) {
      for (int k = 1; k <= lev1; ++k) {
        ASSERT_EQ(state().omega(k, i, lat, 1), 0.0)
            << "零散度下 omega 非零 @(k,i,j)=" << k << ',' << i << ',' << lat;
      }
    }
  }
}

// filter_w 与 filter_tn/filter_uv 是同一段代码，只差末尾的 wlimit 钳制。回调用
// 恒等，把通信与钳制分开来看。
TEST_F(SwdotTest, FilterWClampsAndFilterUpdatedDoesNot) {
  const int lev1 = 3;
  const int lon0 = 5;
  const int lon1 = 20;
  const int lat0 = 10;
  const int lat1 = 20;
  int seen_order = 0;
  tiegcm::RingFilterKind seen_kind = tiegcm::RingFilterKind::kOplus;
  std::array<int, 3> seen_origin{};
  std::array<std::size_t, 3> seen_extent{};
  const tiegcm::GlobalRingFilter identity = [&](tiegcm::Field<3>* f, int order,
                                                tiegcm::RingFilterKind kind) {
    seen_order = order;
    seen_kind = kind;
    seen_origin = f->Origin();
    seen_extent = f->Extent();
  };

  // 域带 ±2 晕区，晕区灌毒值：filter_w 只碰 [lon0,lon1]×[lat0,lat1]。
  auto make = [&]() {
    tiegcm::Field<3> f({1, lon0 - 2, lat0 - 2}, {lev1, lon1 + 2, lat1 + 2});
    for (int j = lat0 - 2; j <= lat1 + 2; ++j) {
      for (int i = lon0 - 2; i <= lon1 + 2; ++i) {
        for (int k = 1; k <= lev1; ++k) {
          f(k, i, j) = kPoison;
        }
      }
    }
    // 四种情形：正负各一个超限、正负各一个不超限。
    for (int j = lat0; j <= lat1; ++j) {
      for (int i = lon0; i <= lon1; ++i) {
        for (int k = 1; k <= lev1; ++k) {
          f(k, i, j) = ClampSample(k, i, j);
        }
      }
    }
    return f;
  };

  tiegcm::Field<3> w = make();
  tiegcm::FilterW(LonMax(), &w, 1, lev1, lon0, lon1, lat0, lat1, identity);
  tiegcm::Field<3> uv = make();
  tiegcm::FilterUpdated(LonMax(), &uv, 1, lev1, lon0, lon1, lat0, lat1,
                        identity, /*order=*/3, tiegcm::RingFilterKind::kLinear);

  EXPECT_EQ(seen_order, 3) << "filter_w/filter_uv 都用 order=3";
  EXPECT_EQ(seen_kind, tiegcm::RingFilterKind::kLinear);
  EXPECT_EQ(seen_origin[1], 1) << "收集来的场必须是整圈经度";
  EXPECT_EQ(seen_extent[1], static_cast<std::size_t>(LonMax()));
  EXPECT_EQ(seen_origin[2], lat0) << "收集来的场纬度不含晕区";
  EXPECT_EQ(seen_extent[2], static_cast<std::size_t>(lat1 - lat0 + 1));

  // oplus 的 filter_op（oplus.F:1261）是同一形状只换 kind。order/kind 从写死提
  // 成参数之后，先钉住它们真的被转发给回调：一条用 Fortran 给 filter_op 的那一
  // 对 (3, kOplus)，一条用人为的 order=2 作探针——现有三个调用点全是 3，不引入
  // 第二个值就没法证明 order 不是又被写死在函数里。
  tiegcm::Field<3> op = make();
  tiegcm::FilterUpdated(LonMax(), &op, 1, lev1, lon0, lon1, lat0, lat1,
                        identity, /*order=*/3, tiegcm::RingFilterKind::kOplus);
  EXPECT_EQ(seen_order, 3) << "filter_op 的 order 也是 3";
  EXPECT_EQ(seen_kind, tiegcm::RingFilterKind::kOplus) << "kind 没转发给回调";

  tiegcm::Field<3> probe = make();
  tiegcm::FilterUpdated(LonMax(), &probe, 1, lev1, lon0, lon1, lat0, lat1,
                        identity, /*order=*/2, tiegcm::RingFilterKind::kLinear);
  EXPECT_EQ(seen_order, 2) << "order 仍然被写死，没走参数";

  for (int j = lat0 - 2; j <= lat1 + 2; ++j) {
    for (int i = lon0 - 2; i <= lon1 + 2; ++i) {
      const bool inside = i >= lon0 && i <= lon1 && j >= lat0 && j <= lat1;
      for (int k = 1; k <= lev1; ++k) {
        if (!inside) {
          ASSERT_EQ(w(k, i, j), kPoison)
              << "filter_w 动了晕区 @(k,i,j)=" << k << ',' << i << ',' << j;
          ASSERT_EQ(uv(k, i, j), kPoison) << "filter_uv 动了晕区";
          continue;
        }
        const double before = ClampSample(k, i, j);
        ASSERT_EQ(uv(k, i, j), before) << "filter_uv 不该钳制 @k=" << k;
        if (k == 3) {
          ASSERT_EQ(w(k, i, j), before)
              << "没超限的值被 filter_w 改了 @k=" << k;
        } else {
          ASSERT_EQ(w(k, i, j), k == 1 ? kLimit : -kLimit)
              << "filter_w 的 wlimit 钳制不对 @k=" << k;
        }
      }
    }
  }
}

// calc_wn（advance.F:969）：omega 取成 k 的线性函数，于是
// 0.5*(omega_k + omega_{k+1}) 就是 k+0.5 处的值。这个「半层」位移能把层的
// 错位抓出来，而不用把原公式重抄一遍。最底一层 lev1 必须是 0。
TEST_F(SwdotTest, CalcWnIsHalfLevelAverageTimesScaleHeight) {
  const int lev1 = Lev1();
  const int lon0 = 1;
  const int lon1 = LonMax();
  const int lat0 = 1;
  const int lat1 = Lat1();
  constexpr int kTime = 1;

  const auto omega = [&](int k, int i, int j, int t) {
    // 两个时间层填不同的值，用来验 CalcWn 真的读了 time_level。
    return (t == kTime ? 0.0 : 1.0e6) + 2.0 * k + 0.01 * i + 0.001 * j;
  };
  const auto scht = [&](int k, int i, int j, int t) {
    return (t == kTime ? 1.0 : -1.0) * 1.0e5 *
           (1.0 + 0.01 * k + 1.0e-4 * i + 1.0e-5 * j);
  };
  for (int j = lat0 - 2; j <= lat1 + 2; ++j) {
    for (int i = lon0 - 2; i <= lon1 + 2; ++i) {
      for (int k = 1; k <= lev1; ++k) {
        for (const int t : {0, 1}) {
          state().omega(k, i, j, t) = omega(k, i, j, t);
          state().scht(k, i, j, t) = scht(k, i, j, t);
        }
        state().wn(k, i, j) = kPoison;
      }
    }
  }

  tiegcm::CalcWn(state(), kTime, 1, lev1, lon0, lon1, lat0, lat1, &state());

  for (int j = lat0; j <= lat1; ++j) {
    for (int i = lon0; i <= lon1; ++i) {
      for (int k = 1; k <= lev1 - 1; ++k) {
        const double midpoint = 2.0 * (k + 0.5) + 0.01 * i + 0.001 * j;
        const double expected = midpoint * scht(k, i, j, kTime);
        ASSERT_NEAR(state().wn(k, i, j), expected, 1.0e-12 * std::abs(expected))
            << "calc_wn 不对 @(k,i,j)=" << k << ',' << i << ',' << j;
      }
      ASSERT_EQ(state().wn(lev1, i, j), 0.0)
          << "calc_wn 的最底一层必须是 0 @(i,j)=" << i << ',' << j;
    }
  }
}

}  // namespace
