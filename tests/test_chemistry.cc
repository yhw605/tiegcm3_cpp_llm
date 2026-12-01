// qinite、elden、qjoule/qjion 与 comp_n2d 的单测（WP3-3 / WP3-4b / WP4-1）。内核
// 与 Fortran 的逐点对拍在 test_fortran_reference；这里管的是那些对拍抓不到的东西：
// 累加而不是覆写、分支比与常数表的位置、底边界矩阵、四次求根结果的搬运关系、以及
// 写回的下标范围与时间层级。
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "chapman.h"
#include "chemrates.h"
#include "comp_ar.h"
#include "comp_n2d.h"
#include "comp_n4s.h"
#include "comp_no.h"
#include "comp_o2o.h"
#include "constants.h"
#include "elden.h"
#include "grid.h"
#include "minor_species.h"
#include "qinite.h"
#include "qjion.h"
#include "qjnno.h"
#include "qjoule.h"
#include "state.h"
#include "test_data.h"
#include "vmath.h"
#include "workspace.h"

namespace {

using tiegcm::DerivedConstants;
using tiegcm::ElectronDensityInput;
using tiegcm::ElectronDensityResult;
using tiegcm::Grid;
using tiegcm::State;
using tiegcm::ThermalWorkspace;
using tiegcm::testing::LoadOneDayGrid;

// 不可能的物理值，用来标记「这里不该被写过」。
constexpr double kSentinel = 1.0e99;

constexpr int kLon0 = 5;
constexpr int kLon1 = 9;
constexpr int kLat0 = 20;
constexpr int kLat1 = 22;

// qinite.F:53 的三个波段权重与 qinite.F:60-66 的截面表，按测试里独立重述的
// 方式写一遍：第一个下标是波段，第二个是组分（o2, o, n2）。
// al·si 对三个组分的列和就是下面这三个和，测试用它们当解析系数。
constexpr double kAl[3] = {1.5e7, 1.5e6, 1.5e6};
constexpr double kSiO2[3] = {1.0e-18, 22.0e-18, 16.0e-18};
constexpr double kSiO1[3] = {0.0, 10.24e-18, 8.40e-18};
constexpr double kSiN2[3] = {0.0, 23.11e-18, 11.61e-18};

[[nodiscard]] double BandSum(const double table[3]) {
  return kAl[0] * table[0] + kAl[1] * table[1] + kAl[2] * table[2];
}

// lbc.F:542 的 alfa 与 lbc.F:36 的 pshelb。
constexpr double kAlfa = 0.22 + 0.014;
constexpr double kPshelb = 0.1154e-5;

class ChemistryTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto grid = LoadOneDayGrid();
    if (!grid) {
      GTEST_SKIP() << "缺一天算例配置：" << grid.error();
    }
    grid_ = *grid;
    constants_ = std::make_unique<DerivedConstants>(grid_, 300, 0);
    state_ = std::make_unique<State>(grid_, kLon0, kLon1, kLat0, kLat1);
    work_ =
        std::make_unique<ThermalWorkspace>(grid_, kLon0, kLon1, kLat0, kLat1);
  }

  // 逐点填 qinite 会读的场。mmr 用随 k 线性变化的廓线，这样任何把 k 接错的
  // 写法都会露出来；两个时间层填不同的值。
  void FillComposition(const double o2_base, const double o1_base,
                       const double he_base, const double n2_base,
                       const double no_base, const double xnmbari_base) {
    const int nlev = grid_.Nlevp1();
    for (int t = 0; t < 2; ++t) {
      for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
        for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
          for (int k = 1; k <= nlev; ++k) {
            const double step = 1.0 + 0.01 * (k - 1) + 0.001 * t;
            state_->o2(k, i, j, t) = o2_base * step;
            state_->o1(k, i, j, t) = o1_base * step;
            state_->he(k, i, j, t) = he_base * step;
            state_->no(k, i, j, t) = no_base * step;
            state_->xnmbari(k, i, j, t) = xnmbari_base * step;
          }
          for (int k = 1; k <= nlev; ++k) {
            state_->n2(k, i, j) = n2_base * (1.0 + 0.01 * (k - 1));
          }
        }
      }
    }
  }

  Grid grid_;
  std::unique_ptr<DerivedConstants> constants_;
  std::unique_ptr<State> state_;
  std::unique_ptr<ThermalWorkspace> work_;
};

// ---------------------------------------------------------------------------
// SpeciesBoundaryMatrix（lbc.F:525-593 的 bndcmp）
// ---------------------------------------------------------------------------

// b 与 fb 由 b=(e/dz-f/2)⁻¹(e/dz+f/2)、fb=(e/dz-f/2)⁻¹g 定义。e 只有 (2,2)=1，
// f=[[1,1,0],[0,-1,0],[0,0,1]]，g=-(alfa,0,pshelb)。设
// h=1/dz、r=(h-0.5)/(h+0.5)，三个矩阵行可以手算成闭式：
//   第一行 (-1, -1-r, 0)   第二行 (0, r, 0)   第三行 (0, 0, -1)
//   fb = (2*alfa, 0, 2*pshelb)
// 氦那一行是 he(-1/2) = -he(1/2) + 2*pshelb，与 dz 完全无关——一个镜像边界。
// 按闭式判而不是重做同一次矩阵乘，所以 Inverse3 用反了（转置、行列颠倒）或
// e/f/g 摆错位置都会露出来。
TEST_F(ChemistryTest, SpeciesBoundaryMatchesClosedForm) {
  const double dz = constants_->Dz();
  const double h = 1.0 / dz;
  const double r = (h - 0.5) / (h + 0.5);
  const tiegcm::SpeciesBoundary b = tiegcm::SpeciesBoundaryMatrix(dz);

  const double want_b[3][3] = {
      {-1.0, -1.0 - r, 0.0}, {0.0, r, 0.0}, {0.0, 0.0, -1.0}};
  const double want_fb[3] = {2.0 * kAlfa, 0.0, 2.0 * kPshelb};
  for (int l = 0; l < 3; ++l) {
    for (int m = 0; m < 3; ++m) {
      EXPECT_NEAR(b.b[l][m], want_b[l][m],
                  1.0e-12 * (std::abs(want_b[l][m]) + 1.0))
          << "b(" << l << "," << m << ")";
    }
    EXPECT_NEAR(b.fb[l], want_fb[l], 1.0e-12 * (std::abs(want_fb[l]) + 1.0))
        << "fb(" << l << ")";
  }
  // O 的那一行只有对角元，且 r 恒小于 1（h>0）；这条把 f(2,2)=-1 的符号钉住。
  EXPECT_GT(r, 0.0);
  EXPECT_LT(r, 1.0);
  EXPECT_DOUBLE_EQ(b.fb[1], 0.0);
}

// ---------------------------------------------------------------------------
// Qinite（qinite.F）
// ---------------------------------------------------------------------------

// 底边界只作用在 k=lev0 那一个界面层上。取 o2=o1=he=0（于是 o2i 的界面平均值
// 全是 0），只有 fb 项能从下面漏进来：o2i(1)=0.5*fb(1)=alfa，往上每一层都是 0。
// 这一条把「底边界只有一层、且用的是 b·psi+fb 而不是别的」钉住。
TEST_F(ChemistryTest, QiniteBottomBoundaryUsesTheLbcMatrix) {
  const int nlev = grid_.Nlevp1();
  // xnmbari 给物理量级（1e13），这样增量在 1 附近而不是 1e-13：后面要用
  // 「逐点等于 0」这种硬断言，增量太小会被浮点舍入吃掉。
  FillComposition(0.0, 0.0, 0.0, 0.0, 0.0, 1.0e13);
  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        work_->vo2(k, i, j) = 0.0;
        work_->vo1(k, i, j) = 0.0;
        work_->vn2(k, i, j) = 0.0;
        work_->beta9n(k, i, j) = 0.0;
        work_->qo2p(k, i, j) = 0.0;
        work_->qop(k, i, j) = 0.0;
        work_->qn2p(k, i, j) = 0.0;
        work_->qnp(k, i, j) = 0.0;
        work_->qtef(k, i, j) = 0.0;
        work_->qnop(k, i, j) = 0.0;
      }
    }
  }
  const int lat = kLat0;
  tiegcm::Qinite(*constants_, *state_, state_->itp, 1, nlev, kLon0, kLon1, lat,
                 work_.get());

  // 只有 xnmbari(1)=1e13 那一层有值：0.67*(Σal·si_o2)*o2i(1)/32，o2i(1)=alfa。
  const double scale = BandSum(kSiO2) / 32.0;
  const double want = 0.67 * kAlfa * scale * 1.0e13;
  EXPECT_NEAR(work_->qo2p(1, kLon0, lat), want, 1.0e-12 * want)
      << "底界面的背景电离率不对";
  for (int k = 2; k <= nlev; ++k) {
    EXPECT_DOUBLE_EQ(work_->qo2p(k, kLon0, lat), 0.0)
        << "k=" << k << " 的界面混合比不该从全零的成分里得到非零值";
  }
  // O 的界面混合比在底界面是 0.5*(b(2,1)*o2 + (b(2,2)+1)*o1 + fb(2))，三个成分
  // 都是 0 且 fb(2)=0，所以 qop 从 k=2 往上全是 0，只有 k=1 剩下 O2 分支的
  // 0.33/0.67 那一份。
  for (int k = 2; k <= nlev; ++k) {
    EXPECT_DOUBLE_EQ(work_->qop(k, kLon0, lat), 0.0);
  }
  EXPECT_NEAR(work_->qop(1, kLon0, lat), (0.33 / 0.67) * want, 1.0e-12 * want)
      << "qop 的底界面增量与 qo2p 的分支比不对";
}

// 分支比与波段权重：0.67/0.33 与 0.86/0.14 与 1.57 是三条独立的比例指纹，
// 不需要知道任何绝对系数就能判，所以把 sa/si/al 表整个搬错也跑不掉。
TEST_F(ChemistryTest, QiniteBranchRatiosAndAccumulation) {
  const int nlev = grid_.Nlevp1();
  // o1=0 让 qop 里只剩 O2 分支那一份，比例才是纯粹的 0.33/0.67。xnmbari 用物理
  // 量级：qinite 的增量本来是 1e-13 这个数级，起点抬到 1.0 就会被浮点舍入整个
  // 吃掉，比值断言会变成噪声。
  FillComposition(0.2, 0.0, 0.01, 0.74, 0.0, 1.0e13);
  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        work_->vo2(k, i, j) = 0.0;
        work_->vo1(k, i, j) = 0.0;
        work_->vn2(k, i, j) = 0.0;
        work_->beta9n(k, i, j) = 0.0;
        for (double* q : {&work_->qo2p(k, i, j), &work_->qop(k, i, j),
                          &work_->qn2p(k, i, j), &work_->qnp(k, i, j),
                          &work_->qtef(k, i, j), &work_->qnop(k, i, j)}) {
          *q = 1.0;  // 累加而不是覆写：起点统一抬到 1
        }
      }
    }
  }
  const int lat = kLat0;
  tiegcm::Qinite(*constants_, *state_, state_->itp, 1, nlev, kLon0, kLon1, lat,
                 work_.get());

  // 增量之间的手算关系，全在 k=2（界面上没有 fb 的痕迹）。
  const double dq_o2 = work_->qo2p(2, kLon0, lat) - 1.0;
  const double dq_o = work_->qop(2, kLon0, lat) - 1.0;
  const double dq_n2 = work_->qn2p(2, kLon0, lat) - 1.0;
  const double dq_n = work_->qnp(2, kLon0, lat) - 1.0;
  const double dq_tef = work_->qtef(2, kLon0, lat) - 1.0;
  EXPECT_GT(dq_o2, 0.0);
  EXPECT_GT(dq_n2, 0.0);
  EXPECT_NEAR(dq_o / dq_o2, 0.33 / 0.67, 1.0e-12) << "qop 里 O2 分支的 0.33";
  EXPECT_NEAR(dq_n / dq_n2, 0.14 / 0.86, 1.0e-12) << "qnp 与 qn2p 的 0.14/0.86";
  EXPECT_NEAR(dq_tef / dq_n2, 1.57, 1.0e-12) << "qtef 的 1.57";

  // 绝对幅度。界面的下标约定是 Fortran 的 o2i(k+1)=0.5*(o2(k)+o2(k+1))，也就是
  // 全层 k 用的是「k-1 与 k 的平均」；xnmbari 则是全层 k 本身。廓线是线性的，
  // 所以在 k=2 这一层：o2i=0.2*(1+0.01*0.5)，xnmbari=1e13*(1+0.01*1)。
  const double o2i = 0.2 * (1.0 + 0.01 * 0.5);
  const double xnmbari = 1.0e13 * (1.0 + 0.01 * 1.0);
  const double want = 0.67 * BandSum(kSiO2) * o2i / 32.0 * xnmbari;
  EXPECT_NEAR(dq_o2, want, 1.0e-12 * want)
      << "背景电离率的绝对幅度（波段权重、rmassinv 或界面下标不对）";

  // 再把 o1 抬起来单独验 O 的背景项走的是 1/16：qinite.F 的 sa/si 两张表只有
  // 第一行（o2）不同，抄表时把 si 换成 sa 就会在这里露出来。
  const double o1i = 0.05 * (1.0 + 0.01 * 0.5);
  for (int k = 1; k <= nlev; ++k) {
    state_->o1(k, kLon0, lat, state_->itp) = 0.05 * (1.0 + 0.01 * (k - 1));
    work_->qo2p(k, kLon0, lat) = 0.0;
    work_->qop(k, kLon0, lat) = 0.0;
  }
  tiegcm::Qinite(*constants_, *state_, state_->itp, 1, nlev, kLon0, kLon1, lat,
                 work_.get());
  const double want_o =
      (0.33 * BandSum(kSiO2) * o2i / 32.0 + BandSum(kSiO1) * o1i / 16.0) *
      xnmbari;
  EXPECT_NEAR(work_->qop(2, kLon0, lat), want_o, 1.0e-12 * want_o)
      << "qop 的 O 背景项用的质量倒数或截面表不对";
  // qnop 没有非零的 beta9n 与 no，两次都必须一点没动。
  for (int k = 1; k <= nlev; ++k) {
    EXPECT_DOUBLE_EQ(work_->qnop(k, kLon0, lat), 1.0)
        << "k=" << k << " 的 qnop 被无中生有了";
  }
}

// 夜里（光学厚度极大）背景电离全部消失，只剩 NO 的电离；这条同时钉住
// exp(-tau) 的作用位置与 qnop 的两支（底層用 no(1) 本身，往上用相邻两层平均）。
TEST_F(ChemistryTest, QiniteNightSideLeavesOnlyNoIonization) {
  const int nlev = grid_.Nlevp1();
  FillComposition(0.2, 0.05, 0.01, 0.74, 3.0e-7, 2.0);
  const double beta9n = 5.0e9 * 2.0e-18;
  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        work_->vo2(k, i, j) = 1.0e30;  // sa*vo >> 1 → exp(-tau)=0
        work_->vo1(k, i, j) = 1.0e30;
        work_->vn2(k, i, j) = 1.0e30;
        work_->beta9n(k, i, j) = beta9n;
        for (double* q : {&work_->qo2p(k, i, j), &work_->qop(k, i, j),
                          &work_->qn2p(k, i, j), &work_->qnp(k, i, j),
                          &work_->qtef(k, i, j), &work_->qnop(k, i, j)}) {
          *q = 0.0;
        }
      }
    }
  }
  const int lat = kLat0;
  tiegcm::Qinite(*constants_, *state_, state_->itp, 1, nlev, kLon0, kLon1, lat,
                 work_.get());

  for (int k = 1; k <= nlev; ++k) {
    EXPECT_DOUBLE_EQ(work_->qo2p(k, kLon0, lat), 0.0) << "k=" << k;
    EXPECT_DOUBLE_EQ(work_->qop(k, kLon0, lat), 0.0) << "k=" << k;
    EXPECT_DOUBLE_EQ(work_->qn2p(k, kLon0, lat), 0.0) << "k=" << k;
    EXPECT_DOUBLE_EQ(work_->qnp(k, kLon0, lat), 0.0) << "k=" << k;
    EXPECT_DOUBLE_EQ(work_->qtef(k, kLon0, lat), 0.0) << "k=" << k;
  }
  // 底层：beta9n*no(1)*xnmbari(1)/30。
  const double want_bottom =
      beta9n * 3.0e-7 * 2.0 / 30.0;  // no(1) 与 xnmbari(1) 的 step 都是 1
  EXPECT_NEAR(work_->qnop(1, kLon0, lat), want_bottom, 1.0e-12 * want_bottom)
      << "qnop 底层用的该是 no(1) 本身";
  // k=2：用 (no(2)+no(1))/2 与 xnmbari(2)。
  const double want_second =
      beta9n * 0.5 * (3.0e-7 * 1.01 + 3.0e-7) * 2.0 * 1.01 / 30.0;
  EXPECT_NEAR(work_->qnop(2, kLon0, lat), want_second, 1.0e-12 * want_second)
      << "qnop 往上第二层起该用相邻两层平均";
  EXPECT_GT(work_->qnop(1, kLon0, lat), 0.0);
}

// 只写请求的那个盒子：晕区列与别的纬度一个字节都不许动。
// 这里不能用大数当哨兵——qinite 是**累加**，1e99 加上物理量级的增量仍然是
// 1e99，「写过了」和「没写」就分不开。用 0 当未写标记，内部点要求严格为正。
TEST_F(ChemistryTest, QiniteWritesOnlyTheRequestedBox) {
  const int nlev = grid_.Nlevp1();
  FillComposition(0.2, 0.05, 0.01, 0.74, 1.0e-7, 1.0e13);
  const int lat = kLat0;
  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        work_->vo2(k, i, j) = 0.0;
        work_->vo1(k, i, j) = 0.0;
        work_->vn2(k, i, j) = 0.0;
        work_->beta9n(k, i, j) = 1.0e-8;
        for (double* q : {&work_->qo2p(k, i, j), &work_->qop(k, i, j),
                          &work_->qn2p(k, i, j), &work_->qnp(k, i, j),
                          &work_->qtef(k, i, j), &work_->qnop(k, i, j)}) {
          *q = 0.0;
        }
      }
    }
  }
  tiegcm::Qinite(*constants_, *state_, state_->itp, 1, nlev, kLon0, kLon1, lat,
                 work_.get());

  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      const bool inside = (i >= kLon0 && i <= kLon1 && j == lat);
      for (int k = 1; k <= nlev; ++k) {
        const double value = work_->qo2p(k, i, j);
        if (inside) {
          EXPECT_GT(value, 0.0) << "内部点 (" << k << "," << i << ") 没写";
          EXPECT_GT(work_->qnop(k, i, j), 0.0) << "内部点 qnop 没写";
        } else {
          EXPECT_DOUBLE_EQ(value, 0.0)
              << "越界写到了 (" << k << "," << i << "," << j << ")";
          EXPECT_DOUBLE_EQ(work_->qnop(k, i, j), 0.0)
              << "越界写到了 qnop (" << k << "," << i << "," << j << ")";
        }
      }
    }
  }
}

// 时间层级：qinite 读的是 dynamics.F 传进来的 itp（dynamics.F:248-256 的六个
// 实参全是 itp），不是 itc。每次只让一个场在两个时间层上差一个已知倍数，其余
// 场置零，这样两条路径的比值是解析已知的——硬编码时间层、或把某个场的层级读错，
// 都会在这里露出来。
TEST_F(ChemistryTest, QiniteReadsTheGivenTimeLevel) {
  const int nlev = grid_.Nlevp1();
  const int itp = state_->itp;
  const int itc = state_->itc;
  const int lat = kLat0;
  auto reset = [&]() {
    for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
      for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
        for (int k = 1; k <= nlev; ++k) {
          work_->vo2(k, i, j) = 0.0;
          work_->vo1(k, i, j) = 0.0;
          work_->vn2(k, i, j) = 0.0;
          work_->beta9n(k, i, j) = 0.0;
          work_->qo2p(k, i, j) = 0.0;
          work_->qop(k, i, j) = 0.0;
          work_->qn2p(k, i, j) = 0.0;
          work_->qnp(k, i, j) = 0.0;
          work_->qtef(k, i, j) = 0.0;
          work_->qnop(k, i, j) = 0.0;
        }
      }
    }
  };
  // 全场统一填成一个随 k 线性的廓线，两个时间层差 factor 倍。
  auto fill = [&](tiegcm::Field<4> State::* field, const double base,
                  const double factor) {
    for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
      for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
        for (int k = 1; k <= nlev; ++k) {
          const double step = 1.0 + 0.01 * (k - 1);
          (*state_.*field)(k, i, j, itp) = base * step;
          (*state_.*field)(k, i, j, itc) = base * step * factor;
        }
      }
    }
  };
  auto zero = [&](tiegcm::Field<4> State::* field) { fill(field, 0.0, 1.0); };
  auto qo2p = [&](int k) { return work_->qo2p(k, kLon0, lat); };
  auto qop = [&](int k) { return work_->qop(k, kLon0, lat); };
  auto qnop = [&](int k) { return work_->qnop(k, kLon0, lat); };

  // 1) 只有 o2 在 itc 上差 2 倍：qo2p 与 qop 都恰好 2 倍。
  zero(&State::o1);
  zero(&State::he);
  zero(&State::no);
  state_->n2.Fill(0.0);
  fill(&State::xnmbari, 1.0e13, 1.0);
  fill(&State::o2, 0.2, 2.0);
  reset();
  tiegcm::Qinite(*constants_, *state_, itp, 1, nlev, kLon0, kLon1, lat,
                 work_.get());
  const double o2p_itp = qo2p(3);
  const double op_itp = qop(3);
  ASSERT_GT(o2p_itp, 0.0);
  reset();
  tiegcm::Qinite(*constants_, *state_, itc, 1, nlev, kLon0, kLon1, lat,
                 work_.get());
  EXPECT_NEAR(qo2p(3) / o2p_itp, 2.0, 1.0e-12)
      << "o2 的界面读值没跟着 time_level 走";
  EXPECT_NEAR(qop(3) / op_itp, 2.0, 1.0e-12)
      << "qop 的 o2 分支没跟着 time_level 走";

  // 2) 只有 o1 差 4 倍，o2 两层相同：qo2p 的比值必须是 1（它不含 o1），
  //    qop 里只有 qbo1 那一份在变。
  fill(&State::o2, 0.2, 1.0);
  fill(&State::o1, 0.05, 4.0);
  reset();
  tiegcm::Qinite(*constants_, *state_, itp, 1, nlev, kLon0, kLon1, lat,
                 work_.get());
  const double o2p_ref = qo2p(3);
  const double op_ref = qop(3);
  ASSERT_GT(op_ref, 0.33 / 0.67 * o2p_ref);
  reset();
  tiegcm::Qinite(*constants_, *state_, itc, 1, nlev, kLon0, kLon1, lat,
                 work_.get());
  EXPECT_NEAR(qo2p(3), o2p_ref, 1.0e-12 * o2p_ref)
      << "qo2p 里混进了 o1 的时间层";
  // qop = (0.33*qbo2 + qbo1)*xnmbari，qbo1 与 o1 成正比，所以
  // 比值 = (0.33*qbo2 + 4*qbo1)/(0.33*qbo2 + qbo1)，用两次实测解出 qbo1。
  const double band_o2 = o2p_ref / 0.67;  // = qbo2*xnmbari
  const double qbo1 = op_ref - 0.33 * band_o2;
  ASSERT_GT(qbo1, 0.0);
  const double want = (0.33 * band_o2 + 4.0 * qbo1);
  EXPECT_NEAR(qop(3), want, 1.0e-12 * want)
      << "o1 的界面读值没跟着 time_level 走";

  // 3) 只有 xnmbari 差 3 倍：两个率都按 3 倍走。
  fill(&State::o1, 0.0, 1.0);
  fill(&State::xnmbari, 1.0e13, 3.0);
  reset();
  tiegcm::Qinite(*constants_, *state_, itp, 1, nlev, kLon0, kLon1, lat,
                 work_.get());
  const double o2p_again = qo2p(3);
  ASSERT_GT(o2p_again, 0.0);
  reset();
  tiegcm::Qinite(*constants_, *state_, itc, 1, nlev, kLon0, kLon1, lat,
                 work_.get());
  EXPECT_NEAR(qo2p(3) / o2p_again, 3.0, 1.0e-12) << "xnmbari 的层级读错了";

  // 4) 夜里（vo* 极大）只剩 NO 的电离：no 差 5 倍，qnop 也差 5 倍。
  //    xnmbari 要退回 factor=1，否则它自己那份倍数会乘进 qnop 的比值里。
  fill(&State::xnmbari, 1.0e13, 1.0);
  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        work_->vo2(k, i, j) = 1.0e30;
        work_->vo1(k, i, j) = 1.0e30;
        work_->vn2(k, i, j) = 1.0e30;
        work_->beta9n(k, i, j) = 1.0e-8;
      }
    }
  }
  fill(&State::no, 1.0e-7, 5.0);
  reset();
  // reset 把 vo* 也清零了，这里重新抬高。
  for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
    for (int k = 1; k <= nlev; ++k) {
      work_->vo2(k, i, lat) = 1.0e30;
      work_->vo1(k, i, lat) = 1.0e30;
      work_->vn2(k, i, lat) = 1.0e30;
      work_->beta9n(k, i, lat) = 1.0e-8;
    }
  }
  tiegcm::Qinite(*constants_, *state_, itp, 1, nlev, kLon0, kLon1, lat,
                 work_.get());
  const double qnop_itp = qnop(2);
  ASSERT_GT(qnop_itp, 0.0);
  EXPECT_DOUBLE_EQ(qo2p(3), 0.0) << "极大光学厚度下不该还有 O2 背景电离";
  for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
    for (int k = 1; k <= nlev; ++k) {
      work_->qnop(k, i, lat) = 0.0;
    }
  }
  tiegcm::Qinite(*constants_, *state_, itc, 1, nlev, kLon0, kLon1, lat,
                 work_.get());
  EXPECT_NEAR(qnop(2) / qnop_itp, 5.0, 1.0e-12) << "no 的层级读错了";
}

// ---------------------------------------------------------------------------
// EldenColumn（elden.F）
// ---------------------------------------------------------------------------

namespace {

// 一纬度带的扁平输入，全部给一个保守但非零的初值，测试里再按需要改单项。
ElectronDensityInput FlatInput(const int nlev, const int nlon) {
  ElectronDensityInput in;
  in.nlev = nlev;
  in.nlon = nlon;
  const std::size_t count = static_cast<std::size_t>(nlev) * nlon;
  auto fill = [&](std::vector<double>* v, const double value) {
    v->assign(count, value);
  };
  fill(&in.xnmbar, 1.0e13);
  fill(&in.o2, 0.2);
  fill(&in.o1, 0.05);
  fill(&in.n2, 0.74);
  fill(&in.n2d, 1.0e-12);
  fill(&in.no, 1.0e-7);
  fill(&in.n4s, 1.0e-9);
  fill(&in.op, 1.0e3);
  fill(&in.op_upd, 1.2e3);
  fill(&in.xiop2p, 0.0);
  fill(&in.xiop2d, 0.0);
  fill(&in.rk1, 2.0e-11);
  fill(&in.rk2, 1.2e-12);
  fill(&in.rk3, 1.8e-10);
  fill(&in.beta9, 1.0e-8);
  fill(&in.ra1, 6.6e-7);
  fill(&in.ra2, 3.9e-7);
  fill(&in.ra3, 2.2e-7);
  fill(&in.qnp, 1.0e-4);
  fill(&in.qnop, 1.0e-3);
  fill(&in.qo2p, 1.0e-2);
  fill(&in.qn2p, 1.0e-2);
  return in;
}

}  // namespace

// 没有任何源（电离率、N4S、NO、xiop2* 全零）时四次方程退化为 a4·x⁴=0，根是 0，
// 被 elden.F:201 夹到 1，再经 nelimit 抬到 100；三种分子离子与 O2+ 全是 0。
// 这是「零源」的解析极限，不依赖求解器的细节。
TEST_F(ChemistryTest, EldenNoProductionGivesTheElectronFloor) {
  ElectronDensityInput in = FlatInput(6, 3);
  for (std::vector<double>* v :
       {&in.qnp, &in.qnop, &in.qo2p, &in.qn2p, &in.no, &in.n4s, &in.xiop2p,
        &in.xiop2d, &in.op, &in.op_upd, &in.n2d, &in.beta9, &in.rk1, &in.rk2,
        &in.rk3}) {
    std::fill(v->begin(), v->end(), 0.0);
  }
  const ElectronDensityResult out = tiegcm::EldenColumn(*constants_, in);
  for (int k = 0; k < in.nlev; ++k) {
    for (int i = 0; i < in.nlon; ++i) {
      const std::size_t at = out.Idx(k, i);
      if (k < in.nlev - 1) {
        EXPECT_DOUBLE_EQ(out.root[at], 1.0) << "k=" << k << " 的根没夹到 1";
        EXPECT_DOUBLE_EQ(out.nplus[at], 0.0);
        EXPECT_DOUBLE_EQ(out.n2p[at], 0.0);
        EXPECT_DOUBLE_EQ(out.nop[at], 0.0);
        EXPECT_DOUBLE_EQ(out.o2p[at], 0.0);
      }
      EXPECT_DOUBLE_EQ(out.electrons[at], 100.0)
          << "k=" << k << " 的电子密度没落到 nelimit";
    }
  }
}

// 电子密度是相邻两层根的几何平均，上下界是三根的外推（elden.F:226-240）。
// 这条不检查根本身（那是 vquart 的事，test_numerics 管），只检查根到电子密度
// 的搬运关系，用返回的 root 反推。廓线必须随 k 变化：均匀气柱里相邻两根几乎
// 相等，几何平均与算术平均在 1e-10 内分不开，那条变异就抓不住。
// 让它变化的旋钮是 op_upd 而不是 q*：FlatInput 这套量级下根由 a3x³+a4x⁴ 的
// fg=op_upd+N+ 主导（实测根 ∝ op_upd 的平方差，即每层 1.42 倍给 1.19 倍），
// 三个 q* 乘 1.42 只把根推 7.5e-6——那已经是四次项之外的分支在管，不是这条
// 用例要量的东西。
TEST_F(ChemistryTest, EldenElectronsAreRootGeometry) {
  ElectronDensityInput in = FlatInput(8, 2);
  for (int k = 0; k < in.nlev; ++k) {
    for (int i = 0; i < in.nlon; ++i) {
      const double decay = std::exp(0.35 * k);  // 随高度指数变化
      in.qo2p[in.Idx(k, i)] = 1.0e-2 * decay;
      in.qn2p[in.Idx(k, i)] = 1.0e-2 * decay;
      in.qnop[in.Idx(k, i)] = 1.0e-3 * decay;
      in.op_upd[in.Idx(k, i)] = 1.2e3 * decay;
    }
  }
  const ElectronDensityResult out = tiegcm::EldenColumn(*constants_, in);
  ASSERT_GT(out.electrons[out.Idx(3, 0)], 100.0) << "这条用例需要落在 100 以上";
  const double r3 = out.root[out.Idx(3, 0)];
  const double r4 = out.root[out.Idx(4, 0)];
  ASSERT_GT(std::max(r3 / r4, r4 / r3), 1.05)
      << "相邻两根几乎相等，几何平均与算术平均分不开";
  for (int i = 0; i < in.nlon; ++i) {
    for (int k = 0; k < in.nlev - 2; ++k) {
      const double want =
          std::sqrt(out.root[in.Idx(k, i)] * out.root[in.Idx(k + 1, i)]);
      EXPECT_NEAR(out.electrons[in.Idx(k + 1, i)], want, 1.0e-10 * want)
          << "k=" << k + 1 << " 不是相邻两根的几何平均";
    }
    const double bottom =
        std::sqrt(out.root[in.Idx(0, i)] * out.root[in.Idx(0, i)] *
                  out.root[in.Idx(0, i)] / out.root[in.Idx(1, i)]);
    EXPECT_NEAR(out.electrons[in.Idx(0, i)], bottom, 1.0e-10 * bottom)
        << "底层的电子密度不是三根外推";
    const int top = in.nlev - 1;
    const double crown =
        std::sqrt(out.root[in.Idx(top - 1, i)] * out.root[in.Idx(top - 1, i)] *
                  out.root[in.Idx(top - 1, i)] / out.root[in.Idx(top - 2, i)]);
    EXPECT_NEAR(out.electrons[in.Idx(top, i)], crown, 1.0e-10 * crown)
        << "顶层的电子密度不是三根外推";
    // 顶层没有根：Fortran 只循环 k=lev0:lev1-1。
    EXPECT_DOUBLE_EQ(out.root[in.Idx(top, i)], 0.0);
  }
}

// N+ 的闭式（elden.F:89-91）。这里按 Fortran 原样重算一遍，专门钉三件容易搞错的
// 事：qnp 用的是 k 与 k+1 的平均、N2D 的质量倒数是 1/14 而不是 1/28
// （cons.F:63-64 就是这么写的）、以及 O 数密度的 1e6 下限（Wu 2024-01）。
TEST_F(ChemistryTest, EldenNitrogenIonMatchesClosedForm) {
  ElectronDensityInput in = FlatInput(6, 3);
  // 让 qnp 随 k 线性变化，k 与 k±1 接错就会露出来。o2 与 o1 都压到极小：这样
  // 分母里 (rk6+rk7)·N(O2) 那一项退到 1e-10，rk8·N(O) 的 1e6 下限（Wu
  // 2024-01）才成为分母的主导项，下限有没有生效就能量出来了。
  for (int k = 0; k < in.nlev; ++k) {
    for (int i = 0; i < in.nlon; ++i) {
      in.qnp[in.Idx(k, i)] = 1.0e-4 * (1.0 + 0.5 * k);
      in.o1[in.Idx(k, i)] = 1.0e-12;  // o1_cm3 = 0.625 << 1e6
      in.o2[in.Idx(k, i)] = 1.0e-12 + 1.0e-13 * i;
    }
  }
  const ElectronDensityResult out = tiegcm::EldenColumn(*constants_, in);
  for (int k = 0; k < in.nlev - 1; ++k) {
    for (int i = 0; i < in.nlon; ++i) {
      const std::size_t here = in.Idx(k, i);
      const std::size_t next = in.Idx(k + 1, i);
      const double o2_cm3 = in.o2[here] / 32.0 * in.xnmbar[here];
      const double o1_cm3 =
          std::max(in.o1[here] / 16.0 * in.xnmbar[here], 1.0e6);
      const double want =
          (0.5 * (in.qnp[here] + in.qnp[next]) + tiegcm::kRk10 * in.op[here] *
                                                     in.n2d[here] *
                                                     in.xnmbar[here] / 14.0) /
          ((tiegcm::kRk6 + tiegcm::kRk7) * o2_cm3 + tiegcm::kRk8 * o1_cm3);
      EXPECT_NEAR(out.nplus[here], want, 1.0e-12 * want) << "k=" << k;
    }
  }
  // 下限生效的痕迹：o1_cm3 若没有 1e6，分母会小得多、nplus 会大得多。
  const std::size_t here = in.Idx(0, 0);
  const double without_floor =
      (0.5 * (in.qnp[here] + in.qnp[here + in.nlon]) +
       tiegcm::kRk10 * in.op[here] * in.n2d[here] * in.xnmbar[here] / 14.0) /
      ((tiegcm::kRk6 + tiegcm::kRk7) * in.o2[here] / 32.0 * in.xnmbar[here] +
       tiegcm::kRk8 * in.o1[here] / 16.0 * in.xnmbar[here]);
  EXPECT_GT(without_floor, 10.0 * out.nplus[here])
      << "o1_cm3 的 1e6 下限没有生效";
}

// N2+ 与 O2+ 的每一条来源分开点亮，逐个确认它确实进了方程。基准情形把
// qn2p/qo2p/qnp/op/op_upd/n2d/xiop2p/xiop2d 全关掉，只留 qnop/beta9·NO/N4S
// ——一是让四次方程仍有 a0=-e·c·(a+b+d)<0（源全清零会退化成 x²(...)=0，那不是
// vquart 保证能解的位形），二是让基准的 N2+ 与 O2+ 恰好为 0。
// 另外三条各点亮一个入口：N2+ 只认 xiop2p/xiop2d/qn2p，O2+ 认 op_upd 与
// xiop2d，而 N+ 谁都不认（它只由 qnp 与 op·N2D 供给）。
// 排序断言（o2p 只喂 d < 同时喂 b 与 d < 直接喂 b）不是干净的入口分离：d 里
// kRk23/kRk16 本身就差 1.667 倍（实测 n2p 比值 13.53/22.55 正是 8.0/4.8），所以
// 把 b 里的 kRk26·xiop2d 整项删掉，排序仍然成立（1.667>1）。那一项由单步对拍
// 的灌回口径判——系数改错会把 ELDEN/O2P 的 seeded 行顶出 1.5e-7。同理
// n2p=d/(e+ra3·Ne)
// 的分子分母同时变，抬源反而让它略降（0.00106499→0.00106429），所以这里只对 N+
// 用等值断言，对 N2+ 只用非零断言。
TEST_F(ChemistryTest, EldenOplusTermsAreSeparateSources) {
  auto baseline = [] {
    ElectronDensityInput in = FlatInput(6, 2);
    for (std::vector<double>* v :
         {&in.qnp, &in.qo2p, &in.qn2p, &in.op, &in.op_upd, &in.n2d, &in.xiop2p,
          &in.xiop2d}) {
      std::fill(v->begin(), v->end(), 0.0);
    }
    return in;
  };
  auto set = [](std::vector<double>* v, const double value) {
    std::fill(v->begin(), v->end(), value);
  };
  const int n = 6 * 2 - 2;  // 参与比对的 (k,i) 数：k<nlev-1

  const ElectronDensityResult plain =
      tiegcm::EldenColumn(*constants_, baseline());
  for (int at = 0; at < n; ++at) {
    EXPECT_DOUBLE_EQ(plain.n2p[at], 0.0) << "没有源就不该有 N2+";
    EXPECT_DOUBLE_EQ(plain.o2p[at], 0.0) << "没有源就不该有 O2+";
    EXPECT_GT(plain.nop[at], 0.0)
        << "NO+ 的源（qnop 与 beta9·NO）还在，不该是 0";
  }

  // 1) 只有 xiop2p：只喂 N2+ 的 d。
  ElectronDensityInput only_p = baseline();
  set(&only_p.xiop2p, 1.0e3);
  const ElectronDensityResult out_p = tiegcm::EldenColumn(*constants_, only_p);
  // 2) 只有 xiop2d：同时喂 d 与 b。
  ElectronDensityInput only_d = baseline();
  set(&only_d.xiop2d, 1.0e3);
  const ElectronDensityResult out_d = tiegcm::EldenColumn(*constants_, only_d);
  // 3) 只有 op_upd：只喂 b（还有 a）。
  ElectronDensityInput only_op = baseline();
  set(&only_op.op_upd, 1.2e3);
  const ElectronDensityResult out_op =
      tiegcm::EldenColumn(*constants_, only_op);
  for (int at = 0; at < n; ++at) {
    EXPECT_GT(out_p.n2p[at], 0.0) << "N2+ 该由 xiop2p 供给（elden.F:117）";
    EXPECT_GT(out_d.n2p[at], 0.0) << "N2+ 该由 xiop2d 供给（elden.F:118）";
    EXPECT_DOUBLE_EQ(out_op.n2p[at], 0.0) << "op_upd 不是 N2+ 的源";
    EXPECT_GT(out_d.o2p[at], 0.0) << "O2+ 该由 xiop2d 供给（elden.F:107）";
    EXPECT_GT(out_op.o2p[at], 0.0) << "O2+ 该由 op_upd 供给（elden.F:105-106）";
    // xiop2p 不进 b，可它的 d 会经 h·d/(e+ra3·Ne) 转成 O2+（N2++O2→O2++N2），
    // 所以 o2p 非零是对的。能分清三条路的是量级，实测 k=2：1.6e-4 / 4.0e-4 /
    // 5.7e4——只喂 d 的那条最小，同时喂 b 与 d 的居中，直接喂 b 的大三个数量级。
    EXPECT_GT(out_p.o2p[at], 0.0);
    EXPECT_LT(out_p.o2p[at], out_d.o2p[at]) << "at=" << at;
    EXPECT_LT(out_d.o2p[at], out_op.o2p[at]) << "at=" << at;
    EXPECT_DOUBLE_EQ(out_p.nplus[at], plain.nplus[at]);
    EXPECT_DOUBLE_EQ(out_d.nplus[at], plain.nplus[at]);
    EXPECT_DOUBLE_EQ(out_op.nplus[at], plain.nplus[at]);
    // 电子密度只能比裸根：这套量级下根只有 45，落在 nelimit=100 之下会被夹平
    // （实测 plain 与 only_p 的 electrons 都是 100）。根是四次方程的原解，
    // 抬源确实动它（44.9467→44.9469），夹过之后就不动了。
    EXPECT_GT(out_p.root[at], plain.root[at]) << "xiop2p 没进四次方程";
    EXPECT_GT(out_d.root[at], plain.root[at]) << "xiop2d 没进四次方程";
    EXPECT_GT(out_op.root[at], plain.root[at]) << "op_upd 没进四次方程";
    EXPECT_GE(out_p.electrons[at], plain.electrons[at]);
    EXPECT_GT(out_op.electrons[at], plain.electrons[at]);
  }
}

// xiop2d 进 b 的那一项（elden.F:107 的
// `rk26*xiop2d*o2*rmassinv_o2`）单独钉一次。上面那条分不开它：xiop2d 同时进 b
// 与 d，而 d 的系数 kRk23 本来就比 kRk16 大 1.667 倍，所以「xiop2d 比 xiop2p
// 给更多 O2+」这个排序把两项混在一起；单步对拍的灌回台账也抓不到它——实测把
// rmassinv_o2 改成 rmassinv_n2（差 32/28=1.14 倍）之后 O2P 的 seeded
// 行仍在 1.5e-7 之下，因为首步的 O2+ 由 rk1·op_upd·O2 主导，这一项只是零头。
// 旋钮是 **n2=0**：d 整块带着 n2 的因子（elden.F:118），所以 d=0、n2p=0、
// h·d/(e+ra3·Ne) 也归零，O2+ 就只剩 b 一条路，闭式是
//   o2p = kRk26·xiop2d·o2/32 / (c + ra2·Ne)，c = xnmbar·rk4·n4s/14
// （no 也置 0，否则 c 里多出 rk5·no/30 那一项；n4s 必须留着，不然 c=0 会让
// a0=-e·c·(a+b+d)=0，四次方程退化）。Ne 用返回的 root，不重解方程。
TEST_F(ChemistryTest, EldenXiop2dEntersBWhenNitrogenIsZero) {
  ElectronDensityInput in = FlatInput(6, 3);
  for (std::vector<double>* v : {&in.n2, &in.no, &in.qo2p, &in.qn2p, &in.qnp,
                                 &in.qnop, &in.op, &in.op_upd, &in.n2d}) {
    std::fill(v->begin(), v->end(), 0.0);
  }
  for (int k = 0; k < in.nlev; ++k) {
    for (int i = 0; i < in.nlon; ++i) {
      // o2 随 (k,i) 变化：闭式里 b 正比于它，抄错分母或漏掉 o2 都要露出来。
      in.o2[in.Idx(k, i)] = 0.2 + 0.01 * k + 0.002 * i;
      in.xiop2d[in.Idx(k, i)] = 1.0e3 + 1.0e2 * k;
    }
  }
  const ElectronDensityResult out = tiegcm::EldenColumn(*constants_, in);
  for (int k = 0; k < in.nlev - 1; ++k) {
    for (int i = 0; i < in.nlon; ++i) {
      const std::size_t here = in.Idx(k, i);
      EXPECT_DOUBLE_EQ(out.n2p[here], 0.0)
          << "n2=0 时 d 该整块为 0（k=" << k << "）";
      EXPECT_DOUBLE_EQ(out.nplus[here], 0.0)
          << "qnp 与 op·n2d 都关了，不该有 N+";
      const double b = tiegcm::kRk26 * in.xiop2d[here] * in.o2[here] *
                       constants_->RmassInvO2();
      const double c = in.xnmbar[here] * tiegcm::kRk4 * in.n4s[here] *
                       constants_->RmassInvN4s();
      const double want = b / (c + in.ra2[here] * out.root[here]);
      ASSERT_GT(want, 0.0);
      EXPECT_NEAR(out.o2p[here], want, 1.0e-12 * want)
          << "k=" << k << " 的 O2+ 不等于 b/(c+ra2·Ne)";
      // nop 走的是另一条路：a=0 且 d=0，所以 nop = c·o2p/(ra1·Ne)。
      const double want_nop =
          c * out.o2p[here] / (in.ra1[here] * out.root[here]);
      EXPECT_NEAR(out.nop[here], want_nop, 1.0e-10 * want_nop)
          << "k=" << k << " 的 NO+ 与只由 o2p 供的闭式不符";
    }
  }
}

// 电荷中性（20 号文档 §7 的 WP3 验收项）。四次方程本身就是中性条件写成的：
//   Ne = op_upd + nplus + n2p(Ne) + o2p(Ne) + nop(Ne)
// nplus 在解方程之前就是代数式，其余三个是解出来之后的代数式，把它们乘开就得到
// a4·Ne⁴+…+a0=0。所以「四种离子加 O+ 减根」的残量就是 vquart 那次求根的残量，
// 与化学率的量级无关——这是对系数装配、求根、离子代数三段的一次独立合验，而不是
// 对 Fortran 的复刻。注意用 root 而不是 electrons：后者是相邻两根的几何平均，
// 界面值与整层值本来就差一个二阶项。
TEST_F(ChemistryTest, EldenRootSatisfiesChargeNeutrality) {
  ElectronDensityInput in = FlatInput(8, 3);
  for (int k = 0; k < in.nlev; ++k) {
    for (int i = 0; i < in.nlon; ++i) {
      const double decay = std::exp(0.35 * k);
      in.qo2p[in.Idx(k, i)] = 1.0e-2 * decay;
      in.qn2p[in.Idx(k, i)] = 1.0e-2 * decay;
      in.qnop[in.Idx(k, i)] = 1.0e-3 * decay;
      in.qnp[in.Idx(k, i)] = 1.0e-4 * (1.0 + 0.5 * k);
      in.op_upd[in.Idx(k, i)] = 1.2e3 * decay;
      in.xiop2p[in.Idx(k, i)] = 1.0e2 * decay;
      in.xiop2d[in.Idx(k, i)] = 1.0e2 * decay;
    }
  }
  const ElectronDensityResult out = tiegcm::EldenColumn(*constants_, in);
  for (int k = 0; k < in.nlev - 1; ++k) {
    for (int i = 0; i < in.nlon; ++i) {
      const std::size_t at = in.Idx(k, i);
      ASSERT_GT(out.root[at], 1.0) << "根落在下限上，中性残量就没意义了";
      const double ions = out.nplus[at] + out.n2p[at] + out.nop[at] +
                          out.o2p[at] + in.op_upd[at];
      const double relative = std::abs(ions - out.root[at]) / out.root[at];
      EXPECT_LT(relative, 1.0e-11)
          << "k=" << k << " i=" << i << " 中性残量 " << relative;
    }
  }
}

// ---------------------------------------------------------------------------
// SolveElectronDensity 的接线
// ---------------------------------------------------------------------------
TEST_F(ChemistryTest, SolveElectronDensityWritesOnlyItcInsideTheBox) {
  const int nlev = grid_.Nlevp1();
  FillComposition(0.2, 0.05, 0.01, 0.74, 1.0e-7, 2.0);
  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        work_->rk1(k, i, j) = 0.0;
        work_->rk2(k, i, j) = 0.0;
        work_->rk3(k, i, j) = 0.0;
        work_->beta9(k, i, j) = 0.0;
        // ra1/ra2/ra3 不能全零：四次方程的首项 a4=ra1·ra2·ra3（elden.F:161），
        // 它是 vquart 最后那步除法的除数（elden.F:323-325），全零就变成 0 除。
        // Fortran 里这三个复合反应率永远不为 0，所以这不是一个真实的位形。
        work_->ra1(k, i, j) = 6.6e-7;
        work_->ra2(k, i, j) = 3.9e-7;
        work_->ra3(k, i, j) = 2.2e-7;
        work_->qnp(k, i, j) = 0.0;
        work_->qnop(k, i, j) = 0.0;
        work_->qo2p(k, i, j) = 0.0;
        work_->qn2p(k, i, j) = 0.0;
      }
    }
  }
  // elden 读的是 state 的 xnmbar 而不是 work 的，上面那段只是把化学率清零。
  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        state_->xnmbar(k, i, j, state_->itp) = 1.0e13;
        state_->n2d(k, i, j, state_->itp) = 1.0e-12;
        state_->n4s(k, i, j, state_->itp) = 1.0e-9;
        state_->op(k, i, j, state_->itp) = 1.0e3;
        state_->op(k, i, j, state_->itc) = 1.2e3;
        for (double* slot :
             {&state_->nplus(k, i, j), &state_->n2p(k, i, j),
              &state_->nop(k, i, j), &state_->ne(k, i, j, state_->itc),
              &state_->o2p(k, i, j, state_->itc),
              &state_->ne(k, i, j, state_->itp),
              &state_->o2p(k, i, j, state_->itp)}) {
          *slot = kSentinel;
        }
      }
    }
  }

  tiegcm::SolveElectronDensity(*constants_, grid_, *work_, kLon0, kLon1, kLat0,
                               kLat1, state_.get());

  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      const bool inside =
          (i >= kLon0 && i <= kLon1 && j >= kLat0 && j <= kLat1);
      for (int k = 1; k <= nlev; ++k) {
        // itc 写了，itp 一个字节都不许动。
        EXPECT_EQ(state_->ne(k, i, j, state_->itp), kSentinel)
            << "elden 不该写 itp 的电子密度";
        EXPECT_EQ(state_->o2p(k, i, j, state_->itp), kSentinel)
            << "elden 不该写 itp 的 O2+";
        if (!inside) {
          EXPECT_EQ(state_->ne(k, i, j, state_->itc), kSentinel)
              << "越界写到电子密度 (" << k << "," << i << "," << j << ")";
          EXPECT_EQ(state_->nplus(k, i, j), kSentinel) << "越界写到 N+";
          continue;
        }
        EXPECT_NE(state_->ne(k, i, j, state_->itc), kSentinel)
            << "内部点没写电子密度";
        if (k < nlev) {
          EXPECT_NE(state_->nplus(k, i, j), kSentinel)
              << "k=" << k << " 没写 N+";
        } else {
          // 顶层：Fortran 的 k=lev0:lev1-1 循环碰不到次要离子。
          EXPECT_EQ(state_->nplus(k, i, j), kSentinel)
              << "elden 不该写顶层的次要离子";
          EXPECT_EQ(state_->n2p(k, i, j), kSentinel);
          EXPECT_EQ(state_->nop(k, i, j), kSentinel);
        }
      }
    }
  }
  // 源为零的列不该凭空长出电子：nelimit=100 是这里唯一的下限。
  EXPECT_GE(state_->ne(3, kLon0, kLat0, state_->itc), 100.0);
}

// ---------------------------------------------------------------------------
// Chapman 留下的太阳天顶角 chi（chapman.F:69-76）
// ---------------------------------------------------------------------------

// chi 原来算完就丢，现在留在 work->chi 里，因为 oplus 的 opflux
//（oplus.F:287-295）要按 80/100 度的判据取昼夜。三条各自钉一个缺陷：本地正午
// 列上的闭式值（公式写错）、整条经度都不为零（只写了一列或干脆没写）、请求之外
// 的纬度行还是 0（写穿了 Surface）。
TEST_F(ChemistryTest, ChapmanKeepsTheSolarZenithAngle) {
  const int nlev = grid_.Nlevp1();
  FillComposition(0.20, 0.05, 0.01, 0.74, 1.0e-8, 1.0e5);
  for (int t = 0; t < 2; ++t) {
    for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
      for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
        for (int k = 1; k <= nlev; ++k) {
          state_->tn(k, i, j, t) = 600.0 + k;
          state_->barm(k, i, j, t) = 29.0;
          state_->z(k, i, j, t) = 0.0;
        }
      }
    }
  }
  work_->tlbc.Fill(200.0);

  const double pi = std::acos(-1.0);
  constexpr int kDay = 172;  // 夏至附近，保证这一纬既有白昼也有黑夜
  // 挑一个让 kLon0 正落在本地正午的 UT：slt = seconds/3600 + glon/15 (mod 24)。
  // kLon0 在 3..nlon+2 里，ModelLongitude 取 glon(i-2)（chapman.F:60-62 的
  // glon0），所以这里用同一个映射而不是重抄一遍周期列的分支。
  double hours = 12.0 - grid_.Glon(kLon0 - 2) / 15.0;
  hours = std::fmod(hours + 24.0, 24.0);
  const double seconds = hours * 3600.0;

  tiegcm::Chapman(*constants_, grid_, *state_, state_->itp, kDay, seconds, 1,
                  nlev, kLon0, kLon1, kLat0, work_.get());

  const double delta = std::atan(std::tan(23.5 * pi / 180.0) *
                                 std::sin(2.0 * pi * (kDay - 80) / 365.0));
  const double rlat = grid_.Glat(kLat0) * pi / 180.0;
  const double want = std::acos(std::clamp(
      std::sin(delta) * std::sin(rlat) + std::cos(delta) * std::cos(rlat), -1.0,
      1.0));
  EXPECT_NEAR(work_->chi(kLon0, kLat0), want, 1.0e-12)
      << "本地正午的天顶角不等于 acos(sin_dec*sinlat+cos_dec*coslat)";

  for (int i = kLon0; i <= kLon1; ++i) {
    // chi 的取值区间是 (0, pi)，Surface 构造时的 0 因此是可靠的「没写过」哨兵。
    EXPECT_GT(work_->chi(i, kLat0), 0.0) << "第 " << i << " 列没被写";
    EXPECT_LE(work_->chi(i, kLat0), pi);
  }
  for (int j = kLat0 + 1; j <= kLat1; ++j) {
    for (int i = kLon0; i <= kLon1; ++i) {
      EXPECT_DOUBLE_EQ(work_->chi(i, j), 0.0)
          << "只请求了 lat=" << kLat0 << "，却写了 " << j << " 行";
    }
  }
}

// ---------------------------------------------------------------------------
// qjoule_ti（qjoule.F:9-90）：进 settei 的离子焦耳加热
// ---------------------------------------------------------------------------

// 手造一根气柱，让 qjoule.F 的每一项都取可手算的整数。五种离子全设 1，于是
// 半层平均离子摩尔质量 m_i=(16+32+14+28+30)/5=24；再把中性 mbar 也设 24，
// mfac=m_n/(m_i+m_n)=0.5。lam1 恒 1e-4，界面平均还是 1e-4。ExB 离子速度
// ui/vi/wi=0（E=0 位形的真实取值），中性风 un=100、vn=50；omega=1e-6、
// scht=1e6 让竖直中性风 vert_vel=0.5*(1e-6+1e-6)*1e6=1.0。于是
//   du=-100, dv=-50, dw=-1  →  du²+dv²+dw²=12501
//   qji_ti = mfac * 0.5*(lam1+lam1) * 12501 = 0.5*1e-4*12501 = 0.62505
// 这条按闭式判而不是重算同一次乘加，所以 m_i 的加权（qjoule.F:63-67 的
// rmass 系数）、mfac 的比值、vert_vel 用 scht 换 omega、界面→半层的 0.5*(k+k+1)
// 平均里任何一处接错都会露出来。顶层 lev1 不写（qjoule.F:87 的注释）。
TEST_F(ChemistryTest, JouleHeatingIonHandColumnMatchesClosedForm) {
  const int nlev = grid_.Nlevp1();
  const int t = state_->itp;
  // 先把输出打上哨兵，用来验证「顶层不写」。
  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        work_->qji_ti(k, i, j) = kSentinel;
      }
    }
  }
  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        state_->op(k, i, j, t) = 1.0;
        state_->o2p(k, i, j, t) = 1.0;
        state_->nplus(k, i, j) = 1.0;
        state_->n2p(k, i, j) = 1.0;
        state_->nop(k, i, j) = 1.0;
        state_->mbar(k, i, j, t) = 24.0;
        state_->omega(k, i, j, t) = 1.0e-6;
        state_->scht(k, i, j, t) = 1.0e6;
        state_->un(k, i, j, t) = 100.0;
        state_->vn(k, i, j, t) = 50.0;
        state_->ui(k, i, j) = 0.0;
        state_->vi(k, i, j) = 0.0;
        state_->wi(k, i, j) = 0.0;
        state_->lam1(k, i, j) = 1.0e-4;
      }
    }
  }

  tiegcm::JouleHeatingIon(*constants_, *state_, t, 1, nlev, kLon0, kLon1, kLat0,
                          kLat1, work_.get());

  const double expected = 0.62505;
  for (int j = kLat0; j <= kLat1; ++j) {
    for (int i = kLon0; i <= kLon1; ++i) {
      for (int k = 1; k <= nlev - 1; ++k) {
        EXPECT_NEAR(work_->qji_ti(k, i, j), expected, 1.0e-12 * expected)
            << "k=" << k << " i=" << i << " j=" << j;
      }
      EXPECT_DOUBLE_EQ(work_->qji_ti(nlev, i, j), kSentinel)
          << "qjoule_ti 不该写顶层 lev1";
    }
  }
}

// ---------------------------------------------------------------------------
// qjoule_tn（qjoule.F:92-185）：中性温度的焦耳加热，写 work->qji_tn
// ---------------------------------------------------------------------------

// 手造气柱的闭式，与上面的 Field<3> 版本（test_temperature 的 NeutralJoule）同
// 一组数：五种速度全设成 ui/vi/wi=0、un=100、vn=50、omega=1e-6×scht=1e6，于是
//   vel_zonal=-100  vel_merid=-50  vel_vert=0.5*(0-1e6*(1e-6+1e-6))=-1
//   qji_tn = 0.5*(1e-4+1e-4)*(100²+50²+1²)*1.5 = 1e-4*12501*1.5 = 1.87515
// 这条判的是生产入口真的读 State 的 time_level 那一层：把 omega 与 scht 在另一
// 个时间层灌成毒值，结果必须一位不动——Fortran 在 dynamics.F:815 传的是 itp，
// 而 dt/duv 用的是 swdot 本步写好的 itc，接错一层不会崩，只会用上错误的垂直速度。
TEST_F(ChemistryTest, JouleHeatingNeutralHandColumnMatchesClosedForm) {
  const int nlev = grid_.Nlevp1();
  const int t = state_->itp;
  const int other = state_->itc;
  // 输出先打哨兵：既验证「顶层不写」，也验证只写 lon0:lon1 与传进来的那一纬。
  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        work_->qji_tn(k, i, j) = kSentinel;
      }
    }
  }
  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        state_->un(k, i, j, t) = 100.0;
        state_->vn(k, i, j, t) = 50.0;
        state_->omega(k, i, j, t) = 1.0e-6;
        state_->scht(k, i, j, t) = 1.0e6;
        state_->ui(k, i, j) = 0.0;
        state_->vi(k, i, j) = 0.0;
        state_->wi(k, i, j) = 0.0;
        state_->lam1(k, i, j) = 1.0e-4;
        // 另一个时间层灌成完全不同的值，读错层就立刻露出来。
        state_->un(k, i, j, other) = 7.0e5;
        state_->vn(k, i, j, other) = -3.0e5;
        state_->omega(k, i, j, other) = 4.0;
        state_->scht(k, i, j, other) = 9.0e7;
      }
    }
  }

  for (int lat = kLat0; lat <= kLat1; ++lat) {
    tiegcm::JouleHeatingNeutral(*state_, t, 1, nlev, kLon0, kLon1, lat, 1.5,
                                work_.get());
  }

  const double expected = 1.87515;
  for (int j = kLat0; j <= kLat1; ++j) {
    for (int i = kLon0; i <= kLon1; ++i) {
      for (int k = 1; k <= nlev - 1; ++k) {
        EXPECT_NEAR(work_->qji_tn(k, i, j), expected, 1.0e-12 * expected)
            << "k=" << k << " i=" << i << " j=" << j;
      }
      EXPECT_DOUBLE_EQ(work_->qji_tn(nlev, i, j), kSentinel)
          << "qjoule_tn 不该写顶层 lev1（qjoule.F:146 的 `do k=lev0,lev1-1`）";
    }
  }
  // 范围外一格必须还是哨兵：这一纬之外与晕区都不该被碰。
  for (int k = 1; k <= nlev; ++k) {
    EXPECT_DOUBLE_EQ(work_->qji_tn(k, kLon0 - 1, kLat0), kSentinel)
        << "qjoule_tn 写了 lon0 之外的列 @k=" << k;
    EXPECT_DOUBLE_EQ(work_->qji_tn(k, kLon0, kLat0 - 1), kSentinel)
        << "qjoule_tn 写了本次调用之外的纬带 @k=" << k;
  }
}

// E=0 的关键性质：ui/vi/wi 全为 0 时 qji_tn 仍然不为 0，因为中性风那三项还在，
// 而 lam1 从 WP3-2 起是真值。这条把「E=0  ⇒ 这块加热可以跳过」的说法钉死——
// 它正是本内核曾经没有调用点时用的理由。
TEST_F(ChemistryTest, JouleHeatingNeutralSurvivesZeroIonVelocity) {
  const int nlev = grid_.Nlevp1();
  const int t = state_->itp;
  work_->qji_tn.Fill(0.0);
  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        state_->ui(k, i, j) = 0.0;
        state_->vi(k, i, j) = 0.0;
        state_->wi(k, i, j) = 0.0;
        state_->un(k, i, j, t) = 1.0e4;
        state_->vn(k, i, j, t) = 0.0;
        state_->omega(k, i, j, t) = 0.0;
        state_->scht(k, i, j, t) = 1.0e6;
        state_->lam1(k, i, j) = 1.0e-4;
      }
    }
  }
  for (int lat = kLat0; lat <= kLat1; ++lat) {
    tiegcm::JouleHeatingNeutral(*state_, t, 1, nlev, kLon0, kLon1, lat, 1.5,
                                work_.get());
  }
  double max_abs = 0.0;
  for (int j = kLat0; j <= kLat1; ++j) {
    for (int i = kLon0; i <= kLon1; ++i) {
      for (int k = 1; k <= nlev - 1; ++k) {
        max_abs = std::max(max_abs, std::abs(work_->qji_tn(k, i, j)));
      }
    }
  }
  EXPECT_GT(max_abs, 1.0) << "E=0 时 qji_tn 塌成 0，中性风项被丢了";
  EXPECT_NEAR(max_abs, 1.5e-4 * 1.0e8, 1.0e-6 * 1.5e4)
      << "零离子速度下的闭式应为 joulefac*lam1*un²";
}

// ---------------------------------------------------------------------------
// qjion（qjion.F）：离子化学加热**累加**进 work->qtotal
// ---------------------------------------------------------------------------

namespace {

// 把 qjion 会读的每一个化学/速率场清零（xnmbar、xnmbari 给一个非零值免得除零），
// 这样 qphoto 与 qic 就完全由测试单独点亮的那一项决定。清零必须彻底：qic 里有
// ne_avg*rk19*xiop2p 这类乘积，任何一个 NaN/垃圾值乘 0 还是 NaN。
void ZeroQjionInputs(State& s, ThermalWorkspace* w, int nlev, int t,
                     double xnmbar_value) {
  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        s.o2(k, i, j, t) = 0.0;
        s.o1(k, i, j, t) = 0.0;
        s.n2(k, i, j) = 0.0;
        s.o2p(k, i, j, t) = 0.0;
        s.op(k, i, j, t) = 0.0;
        s.n4s(k, i, j, t) = 0.0;
        s.n2d(k, i, j, t) = 0.0;
        s.no(k, i, j, t) = 0.0;
        s.ne(k, i, j, t) = 0.0;
        s.n2p(k, i, j) = 0.0;
        s.nplus(k, i, j) = 0.0;
        s.nop(k, i, j) = 0.0;
        s.xiop2p(k, i, j) = 0.0;
        s.xiop2d(k, i, j) = 0.0;
        s.xnmbar(k, i, j, t) = xnmbar_value;
        s.xnmbari(k, i, j, t) = xnmbar_value;
        w->qo2p(k, i, j) = 0.0;
        w->qop(k, i, j) = 0.0;
        w->qn2p(k, i, j) = 0.0;
        w->qnop(k, i, j) = 0.0;
        w->qnp(k, i, j) = 0.0;
        w->qop2d(k, i, j) = 0.0;
        w->qop2p(k, i, j) = 0.0;
        w->rk1(k, i, j) = 0.0;
        w->rk2(k, i, j) = 0.0;
        w->rk3(k, i, j) = 0.0;
        w->ra1(k, i, j) = 0.0;
        w->ra2(k, i, j) = 0.0;
        w->ra3(k, i, j) = 0.0;
        w->rk19(k, i, j) = 0.0;
        w->rk20(k, i, j) = 0.0;
        w->rk25(k, i, j) = 0.0;
      }
    }
  }
}

}  // namespace

// 零源极限：七种电离率全 0 → qphoto=0；所有化学项全 0 → term1+term2=0，被
// qjion.F:110 夹到 1e-20。几何平均 sqrt(1e-20*1e-20)=1e-20，于是每层
// qtotal += 0 + 1e-20。这条把「qic 有 1e-20 下限」钉住——没有这个 max，
// qtotal 会保持预置的 0，测试立刻失败。
TEST_F(ChemistryTest, QjionZeroSourceLeavesOnlyTheClampFloor) {
  const int nlev = grid_.Nlevp1();
  const int t = state_->itp;
  const int lat = kLat0;
  ZeroQjionInputs(*state_, work_.get(), nlev, t, 1.0);
  for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
    for (int k = 1; k <= nlev; ++k) {
      work_->qtotal(k, i, lat) = 0.0;
    }
  }

  tiegcm::IonChemistryHeating(*constants_, *state_, t, 1, nlev, kLon0, kLon1,
                              lat, work_.get());

  for (int i = kLon0; i <= kLon1; ++i) {
    for (int k = 1; k <= nlev; ++k) {
      EXPECT_NEAR(work_->qtotal(k, i, lat), 1.0e-20, 1.0e-30)
          << "k=" << k << " i=" << i << " 的 qic 没被夹到 1e-20";
    }
  }
}

// 累加而非覆盖：预置 qtotal=5.0，只点亮 qo2p=1（qtot=1），xnmbari=1e13。于是
// qphoto = 1*0.05*35*avo*evergs/1e13，每层 qtotal 应变成 5.0+qphoto（化学项仍
// 是被夹住的 1e-20，可忽略）。qphoto 取 ~0.169 与预置的 5.0 同量级，所以「+=」
// 与「=」的区别（差 5.0）远大于浮点容差——覆盖写会立刻露出来。
TEST_F(ChemistryTest, QjionAccumulatesPhotoHeatingOntoExistingQtotal) {
  const int nlev = grid_.Nlevp1();
  const int t = state_->itp;
  const int lat = kLat0;
  const double kXnmbari = 1.0e13;
  const double kPreSet = 5.0;
  ZeroQjionInputs(*state_, work_.get(), nlev, t, kXnmbari);
  for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
    for (int k = 1; k <= nlev; ++k) {
      work_->qo2p(k, i, lat) = 1.0;  // qtot = 1，其余六种仍是 0
      work_->qtotal(k, i, lat) = kPreSet;
    }
  }

  tiegcm::IonChemistryHeating(*constants_, *state_, t, 1, nlev, kLon0, kLon1,
                              lat, work_.get());

  // qphoto = qtot * 0.05 * 35 * avo * evergs / xnmbari（qjion.F:82-84）。
  const double qphoto =
      1.0 * 0.05 * 35.0 * constants_->Avo() * constants_->Evergs() / kXnmbari;
  const double expected = kPreSet + qphoto;
  for (int i = kLon0; i <= kLon1; ++i) {
    for (int k = 1; k <= nlev; ++k) {
      EXPECT_NEAR(work_->qtotal(k, i, lat), expected, 1.0e-9 * expected)
          << "k=" << k << " i=" << i << " 不是 5.0+qphoto（可能是覆盖而非累加）";
    }
  }
}

// ---------------------------------------------------------------------------
// comp_n2d（comp_n2d.F）：N(2D) 的源汇与两条边界条件
// ---------------------------------------------------------------------------

namespace {

// comp_n2d 会读的六个速率/加热场与它读的五个组分，铺成「每一项都可分辨」的一组数：
// qtef/ne/n2p/nop 随 k 变化（qtef 与 ne 的界面平均用的是 k 和 k+1，接错相邻层
// 立刻露出来），其余给常量。两个时间层由调用方指定，时间层那一条用例改另一半。
void FillN2dInputs(const Grid& grid, State& s, ThermalWorkspace& w, int t) {
  const int nlev = grid.Nlevp1();
  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        s.xnmbar(k, i, j, t) = 1.0e11;
        s.xnmbari(k, i, j, t) = 1.0e11;
        s.o1(k, i, j, t) = 0.4;
        s.o2(k, i, j, t) = 0.2;
        s.no(k, i, j, t) = 0.01;
        s.op(k, i, j, t) = 0.05;
        s.ne(k, i, j, t) = 4.0 * (1.0 + 0.5 * k);
        s.n2p(k, i, j) = 1.0e3 * k;
        s.nop(k, i, j) = 1.0e2 * k;
        w.qtef(k, i, j) = 1.0e6 * k;
        w.beta2(k, i, j) = 2.0e-16;
        w.beta5(k, i, j) = 3.0e-7;
        w.rk3(k, i, j) = 3.0e-12;
        w.ra1(k, i, j) = 4.0e-7;
        w.ra3(k, i, j) = 5.0e-7;
      }
    }
  }
}

// 下面这几个闭式里的数字全部独立重述：brn2d=0.6、rmass_n2d=14（comp_n2d.F:24-26）、
// 1/32、1/16、1/30（三个组分的 1/rmass）、beta4=7.0e-13、beta6=7.0e-11、
// beta7=1.06e-5、rk10=1.3e-10、分支比 0.85 与 0.9（写在 comp_n2d.F:122-134 的
// 式子里）。
constexpr double kBrn2d = 0.6;
constexpr double kRmassN2d = 14.0;

// 电子密度取一条随 k 单调、但相邻两层差别不大的廓线：这样 sqrt(ne(k)ne(k+1))
// 既不等于 ne(k) 也不等于 ne(k+1)，把界面几何平均写成单层值会立刻露出来。
[[nodiscard]] double N2dNe(int k) { return 4.0 * (1.0 + 0.5 * k); }

[[nodiscard]] double N2dNeSqrt(int k) {
  return std::sqrt(N2dNe(k) * N2dNe(k + 1));
}

[[nodiscard]] double N2dProd(int k) {
  return 0.5 * (1.0e6 * k + 1.0e6 * (k + 1)) * kBrn2d +
         3.0e-12 * (1.0e3 * k) * 1.0e11 * 0.4 / 16.0 +
         (4.0e-7 * (1.0e2 * k) * 0.85 + 5.0e-7 * (1.0e3 * k) * 0.9) *
             N2dNeSqrt(k);
}

[[nodiscard]] double N2dLoss(int k) {
  return -(1.0e11 * (2.0e-16 * 0.2 / 32.0 + 7.0e-13 * 0.4 / 16.0 +
                     7.0e-11 * 0.01 / 30.0) +
          1.06e-5 + 3.0e-7 * N2dNeSqrt(k) + 1.3e-10 * 0.05);
}

}  // namespace

// 每一项都要在，且带 Fortran 的记账符号：loss 是**负的**。这一条按闭式判，系数
// 全用测试里独立重述的字面量，所以 brn2d、0.85/0.9、1/30 这类数写错、或者把
// sqrt(ne(k)ne(k+1)) 顺手改成单层值都会露出来。
TEST_F(ChemistryTest, CompN2DProductionAndLossMatchClosedForm) {
  const int nlev = grid_.Nlevp1();
  FillN2dInputs(grid_, *state_, *work_, state_->itp);
  tiegcm::MinorSpeciesData data(grid_, kLon0, kLon1, kLat0, kLat1);
  data.prod.Fill(kSentinel);
  data.loss.Fill(kSentinel);

  const int lat = kLat0;
  tiegcm::CompN2D(*constants_, *state_, state_->itp, *work_, 1, nlev, kLon0,
                  kLon1, lat, &data);

  ASSERT_LT(N2dLoss(1), 0.0) << "损失项必须带 Fortran 的负号";
  for (int i = kLon0; i <= kLon1; ++i) {
    for (int k = 1; k <= nlev - 1; ++k) {
      EXPECT_NEAR(data.prod(k, i, lat), N2dProd(k), 1.0e-12 * N2dProd(k))
          << "k=" << k << " i=" << i << " 的产生不对";
      EXPECT_NEAR(data.loss(k, i, lat), N2dLoss(k),
                  1.0e-12 * std::abs(N2dLoss(k)))
          << "k=" << k << " i=" << i << " 的损失不对";
    }
    // 顶层不写（Fortran 的 `do k=lev0,lev1-1`），minor 的系数也只装配到 lev1-1。
    EXPECT_DOUBLE_EQ(data.prod(nlev, i, lat), kSentinel)
        << "comp_n2d 写了顶层 prod @i=" << i;
    EXPECT_DOUBLE_EQ(data.loss(nlev, i, lat), kSentinel)
        << "comp_n2d 写了顶层 loss @i=" << i;
  }
}

// 下边界是纯 Dirichlet（A=0、B=1），C 是光化学平衡的那比值；上边界是零通量
// （ubc=0）。范围与内容一起判：lbc 的三个分量、ubc 的每一列都要落位，而且只落在
// 本次调用的那条纬带上。
TEST_F(ChemistryTest, CompN2DBoundariesAreDirichletAndZeroFlux) {
  const int nlev = grid_.Nlevp1();
  FillN2dInputs(grid_, *state_, *work_, state_->itp);
  tiegcm::MinorSpeciesData data(grid_, kLon0, kLon1, kLat0, kLat0 + 1);
  data.lbc.Fill(kSentinel);
  for (int i = kLon0; i <= kLon1; ++i) {
    for (int j = kLat0; j <= kLat0 + 1; ++j) {
      data.ubc(i, j) = kSentinel;
    }
  }

  const int lat = kLat0;
  tiegcm::CompN2D(*constants_, *state_, state_->itp, *work_, 1, nlev, kLon0,
                  kLon1, lat, &data);

  // C = -rmass_n2d/xnmbari · qtef(1)·brn2d / (xnmbari·(β2·o2/32 + β4·o1/16 +
  // β6·no/30) + β7 + β5·ne(1))。分母用的是 ne(1) 本身而不是界面几何平均——与
  // prod/loss 里那个 sqrt 是两回事，所以这里是 ne(1)=4·(1+0.5·1)=6。
  const double want_c =
      -kRmassN2d / 1.0e11 * (1.0e6 * 1) * kBrn2d /
      (1.0e11 * (2.0e-16 * 0.2 / 32.0 + 7.0e-13 * 0.4 / 16.0 +
                 7.0e-11 * 0.01 / 30.0) +
       1.06e-5 + 3.0e-7 * 6.0);
  for (int i = kLon0; i <= kLon1; ++i) {
    EXPECT_DOUBLE_EQ(data.lbc(1, i, lat), 0.0) << "A 不是 0 @i=" << i;
    EXPECT_DOUBLE_EQ(data.lbc(2, i, lat), 1.0) << "B 不是 1 @i=" << i;
    EXPECT_NEAR(data.lbc(3, i, lat), want_c, 1.0e-12 * std::abs(want_c))
        << "C 不对 @i=" << i;
    EXPECT_DOUBLE_EQ(data.ubc(i, lat), 0.0) << "顶边界不是零通量 @i=" << i;
    for (int l = 1; l <= 3; ++l) {
      EXPECT_DOUBLE_EQ(data.lbc(l, i, lat + 1), kSentinel)
          << "comp_n2d 写了相邻纬带的 lbc(" << l << ") @i=" << i;
    }
    EXPECT_DOUBLE_EQ(data.ubc(i, lat + 1), kSentinel)
        << "comp_n2d 写了相邻纬带的 ubc @i=" << i;
  }
}

// comp_n2d 读的是调用方给的那个时间层（dynamics.F 传 itp）。把 itc 那一层铺成
// 完全不同的值应当一个数都不影响输出；反过来按 itc 调用，输出必须变——后半个
// 判据是为了前半个不是「它根本没读组分」的空洞真话。这与 AdvanceMinor 的 omega
// 时间层是同一类陷阱：读错层不会崩，只会让化学慢一步。
TEST_F(ChemistryTest, CompN2DReadsTheGivenTimeLevel) {
  const int nlev = grid_.Nlevp1();
  const int itp = state_->itp;
  const int itc = state_->itc;
  FillN2dInputs(grid_, *state_, *work_, itp);
  tiegcm::MinorSpeciesData data(grid_, kLon0, kLon1, kLat0, kLat1);

  const int lat = kLat0;
  tiegcm::CompN2D(*constants_, *state_, itp, *work_, 1, nlev, kLon0, kLon1, lat,
                  &data);
  std::vector<double> want;
  for (int i = kLon0; i <= kLon1; ++i) {
    for (int k = 1; k <= nlev - 1; ++k) {
      want.push_back(data.prod(k, i, lat));
    }
  }

  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        state_->o1(k, i, j, itc) = 3.0;
        state_->o2(k, i, j, itc) = 3.0;
        state_->no(k, i, j, itc) = 3.0;
        state_->op(k, i, j, itc) = 3.0;
        state_->ne(k, i, j, itc) = 3.0e11;
        state_->xnmbar(k, i, j, itc) = 3.0e11;
        state_->xnmbari(k, i, j, itc) = 3.0e11;
      }
    }
  }
  data.prod.Fill(kSentinel);
  tiegcm::CompN2D(*constants_, *state_, itp, *work_, 1, nlev, kLon0, kLon1, lat,
                  &data);
  for (int i = kLon0; i <= kLon1; ++i) {
    for (int k = 1; k <= nlev - 1; ++k) {
      EXPECT_DOUBLE_EQ(data.prod(k, i, lat), want[(i - kLon0) * (nlev - 1) +
                                                  (k - 1)])
          << "comp_n2d 偷看了另一个时间层的组分 @k=" << k << " i=" << i;
    }
  }

  data.prod.Fill(kSentinel);
  tiegcm::CompN2D(*constants_, *state_, itc, *work_, 1, nlev, kLon0, kLon1, lat,
                  &data);
  EXPECT_NE(data.prod(1, kLon0, lat), want.front())
      << "按 itc 调用读出同一份结果，说明它根本没读输入";
}

// ---------------------------------------------------------------------------
// comp_n4s（comp_n4s.F）：N(4S) 的源汇与两条边界条件
// ---------------------------------------------------------------------------

namespace {

// comp_n4s 的输入位形。数值与 comp_n2d 那一组刻意错开（`xnmbar` 与 `xnmbari`
// 取不同的值，好让底边界里那个只用 xnmbari 的式子不会与 prod/loss 里那个只用
// xnmbar 的式子互相顶包；`n2/nplus/o2p/beta8/beta17` 是 n4s 独有的输入）。
constexpr double kN4sXnmbar = 1.0e11;
constexpr double kN4sXnmbari = 1.2e11;
constexpr double kN4sO1 = 0.4;
constexpr double kN4sO2 = 0.2;
constexpr double kN4sNo = 0.01;
constexpr double kN4sN2 = 0.7;
constexpr double kN4sOp = 0.05;
constexpr double kN4sO2p = 0.06;
constexpr double kN4sBeta1 = 1.0e-15;
constexpr double kN4sBeta3 = 2.0e-13;
constexpr double kN4sBeta5 = 3.0e-7;
constexpr double kN4sBeta17 = 1.0e-11;
constexpr double kN4sRk2 = 1.0e-13;
constexpr double kN4sRa1 = 4.0e-7;
constexpr double kN4sRa3 = 5.0e-7;
// 本步 minor_n2d 写好的那一份，与上一时刻的那一份差 75 倍。
constexpr double kN4sN2dItc = 0.012;
constexpr double kN4sN2dItp = 0.9;

[[nodiscard]] double N4sNe(int k) { return 4.0 * (1.0 + 0.5 * k); }
[[nodiscard]] double N4sBeta8(int k) { return 4.0e-12 * (1.0 + 0.1 * k); }
[[nodiscard]] double N4sNeAvg(int k) { return 0.5 * (N4sNe(k) + N4sNe(k + 1)); }
[[nodiscard]] double N4sNeSqrt(int k) {
  return std::sqrt(N4sNe(k) * N4sNe(k + 1));
}

// 闭式里的数字全部按 comp_n4s.F:122-156 独立重述：`1-brn2d`（N2 电离分给 N4S 的
// 那一份，与 comp_n2d 的 brn2d 互补）、分支比 0.15 与 1.1（N2D 那两条是 0.85 与
// 0.9）、beta4=7.0e-13、beta7=1.06e-5、rk4=1.0e-10、rk6=4.0e-10、rk8=1.0e-12、
// rmass_n4s=14 与 1/14、1/32、1/16、1/30、1/28。
[[nodiscard]] double N4sProd(const int k) {
  return 0.5 * (1.0e6 * k + 1.0e6 * (k + 1)) * (1.0 - 0.6) +
         kN4sXnmbar *
             (kN4sN2dItc / 14.0 *
                  (kN4sXnmbar * 7.0e-13 * kN4sO1 / 16.0 +
                   kN4sBeta5 * N4sNeAvg(k) + 1.06e-5) +
              0.5 * (N4sBeta8(k) + N4sBeta8(k + 1)) * kN4sNo / 30.0) +
         kN4sXnmbar * (kN4sRk2 * kN4sOp * kN4sN2 / 28.0 +
                       4.0e-10 * (2.0e2 * k) * kN4sO2 / 32.0 +
                       1.0e-12 * (2.0e2 * k) * kN4sO1 / 16.0) +
         N4sNeSqrt(k) *
             (kN4sRa1 * (1.0e2 * k) * 0.15 + kN4sRa3 * (1.0e3 * k) * 1.1);
}

// `rk4*o2p` 在括号**外**——Fortran 的这两项缩放不同（一条乘 xnmbar，一条不乘），
// 抄成同一层括号就差 xnmbar 的量级。
[[nodiscard]] double N4sLoss(const int k) {
  return -(kN4sXnmbar * (kN4sBeta1 * kN4sO2 / 32.0 +
                         kN4sBeta3 * kN4sNo / 30.0 +
                         kN4sXnmbar * kN4sBeta17 * kN4sO1 / 16.0 * kN4sN2 / 28.0)) -
         1.0e-10 * kN4sO2p;
}

[[nodiscard]] double N4sLbcC() {
  const int k = 1;
  return -14.0 / kN4sXnmbari *
         (1.0e6 * k * (1.0 - 0.6) / kN4sXnmbari +
          kN4sN2dItc / 14.0 *
              (7.0e-13 * kN4sXnmbari * kN4sO1 / 16.0 +
               kN4sBeta5 * N4sNe(k) + 1.06e-5) +
          N4sBeta8(k) * kN4sNo / 30.0) /
         (kN4sBeta1 * kN4sO2 / 32.0 + kN4sBeta3 * kN4sNo / 30.0 +
          kN4sXnmbari * kN4sBeta17 * kN4sO1 / 16.0 * kN4sN2 / 28.0);
}

void FillN4sInputs(const Grid& grid, State& s, ThermalWorkspace& w) {
  const int nlev = grid.Nlevp1();
  const int itp = s.itp;
  const int itc = s.itc;
  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        s.xnmbar(k, i, j, itp) = kN4sXnmbar;
        s.xnmbari(k, i, j, itp) = kN4sXnmbari;
        s.o1(k, i, j, itp) = kN4sO1;
        s.o2(k, i, j, itp) = kN4sO2;
        s.no(k, i, j, itp) = kN4sNo;
        s.op(k, i, j, itp) = kN4sOp;
        s.o2p(k, i, j, itp) = kN4sO2p;
        s.ne(k, i, j, itp) = N4sNe(k);
        s.n2(k, i, j) = kN4sN2;
        s.n2p(k, i, j) = 1.0e3 * k;
        s.nop(k, i, j) = 1.0e2 * k;
        s.nplus(k, i, j) = 2.0e2 * k;
        s.n2d(k, i, j, itc) = kN4sN2dItc;
        s.n2d(k, i, j, itp) = kN4sN2dItp;
        w.qtef(k, i, j) = 1.0e6 * k;
        w.beta1(k, i, j) = kN4sBeta1;
        w.beta3(k, i, j) = kN4sBeta3;
        w.beta5(k, i, j) = kN4sBeta5;
        w.beta8(k, i, j) = N4sBeta8(k);
        w.beta17(k, i, j) = kN4sBeta17;
        w.rk2(k, i, j) = kN4sRk2;
        w.ra1(k, i, j) = kN4sRa1;
        w.ra3(k, i, j) = kN4sRa3;
      }
    }
  }
}

}  // namespace

// 四支产生与两支损失逐项对上，界取 $10^{-12}$ 相对。这一条能抓的错包括：把
// `1-brn2d` 写成 `brn2d`、把 0.15/1.1 抄成 comp_n2d 的 0.85/0.9、把 beta5 那项的
// 算术平均写成 sqrt（同一个函数里两种界面平均并存）、把 `rk4*o2p` 挪进括号、
// 以及 `rk2` 少乘一个 `n2`。
TEST_F(ChemistryTest, CompN4SProductionAndLossMatchClosedForm) {
  const int nlev = grid_.Nlevp1();
  FillN4sInputs(grid_, *state_, *work_);
  tiegcm::MinorSpeciesData data(grid_, kLon0, kLon1, kLat0, kLat1);
  data.prod.Fill(kSentinel);
  data.loss.Fill(kSentinel);
  data.lbc.Fill(kSentinel);
  for (int i = kLon0; i <= kLon1; ++i) {
    data.ubc(i, kLat0) = kSentinel;
  }

  const int lat = kLat0;
  tiegcm::CompN4S(*constants_, *state_, state_->itp, *work_, 1, nlev, kLon0,
                  kLon1, lat, &data);

  ASSERT_LT(N4sLoss(1), 0.0) << "损失项必须带 Fortran 的负号";
  for (int i = kLon0; i <= kLon1; ++i) {
    for (int k = 1; k <= nlev - 1; ++k) {
      EXPECT_NEAR(data.prod(k, i, lat), N4sProd(k), 1.0e-12 * N4sProd(k))
          << "k=" << k << " i=" << i << " 的产生不对";
      EXPECT_NEAR(data.loss(k, i, lat), N4sLoss(k),
                  1.0e-12 * std::abs(N4sLoss(k)))
          << "k=" << k << " i=" << i << " 的损失不对";
    }
    EXPECT_DOUBLE_EQ(data.prod(nlev, i, lat), kSentinel)
        << "comp_n4s 写了顶层 prod @i=" << i;
    EXPECT_DOUBLE_EQ(data.loss(nlev, i, lat), kSentinel)
        << "comp_n4s 写了顶层 loss @i=" << i;
    // 下边界同样是纯 Dirichlet（A=0、B=1），C 是那条光化学平衡；顶边界零通量。
    EXPECT_DOUBLE_EQ(data.lbc(1, i, lat), 0.0) << "A 不是 0 @i=" << i;
    EXPECT_DOUBLE_EQ(data.lbc(2, i, lat), 1.0) << "B 不是 1 @i=" << i;
    EXPECT_NEAR(data.lbc(3, i, lat), N4sLbcC(),
                1.0e-12 * std::abs(N4sLbcC()))
        << "C 不对 @i=" << i;
    EXPECT_DOUBLE_EQ(data.ubc(i, lat), 0.0) << "顶边界不是零通量 @i=" << i;
  }
}

// **n2d 读的是 itc**（dynamics.F:524，注释写着 from sub comp_n2d）：本步刚由
// minor_n2d 写好的那一份。itp 那一份灌成 75 倍大的值，输出必须与它无关；反过来
// 把 itc 归零，n2d 那一支就得从四支产生里消失。次序接错不会崩，只会让 N4S 用
// 一整天以前的 N2D——这正是本轮接线位置要钉住的东西。
TEST_F(ChemistryTest, CompN4SReadsThisStepsN2dNotThePreviousOne) {
  const int nlev = grid_.Nlevp1();
  FillN4sInputs(grid_, *state_, *work_);
  tiegcm::MinorSpeciesData data(grid_, kLon0, kLon1, kLat0, kLat1);

  const int lat = kLat0;
  const int itp = state_->itp;
  const int itc = state_->itc;
  tiegcm::CompN4S(*constants_, *state_, itp, *work_, 1, nlev, kLon0, kLon1, lat,
                  &data);
  const double want_prod_1 = data.prod(1, kLon0, lat);
  const double want_lbc_c = data.lbc(3, kLon0, lat);
  ASSERT_NEAR(want_prod_1, N4sProd(1), 1.0e-12 * N4sProd(1));

  // itp 的那一份改成荒谬值：输出必须一位不动。
  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        state_->n2d(k, i, j, itp) = 5.0;
      }
    }
  }
  data.prod.Fill(kSentinel);
  data.lbc.Fill(kSentinel);
  tiegcm::CompN4S(*constants_, *state_, itp, *work_, 1, nlev, kLon0, kLon1, lat,
                  &data);
  EXPECT_DOUBLE_EQ(data.prod(1, kLon0, lat), want_prod_1)
      << "comp_n4s 读了 n2d 的 itp 层";
  EXPECT_DOUBLE_EQ(data.lbc(3, kLon0, lat), want_lbc_c)
      << "下边界的 C 读了 n2d 的 itp 层";

  // itc 归零：n2d 那一支（含 beta4/beta5/beta7 三条）必须整块消失。
  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        state_->n2d(k, i, j, itc) = 0.0;
      }
    }
  }
  data.prod.Fill(kSentinel);
  tiegcm::CompN4S(*constants_, *state_, itp, *work_, 1, nlev, kLon0, kLon1, lat,
                  &data);
  const double without_n2d =
      want_prod_1 -
      kN4sXnmbar * (kN4sN2dItc / 14.0 *
                        (kN4sXnmbar * 7.0e-13 * kN4sO1 / 16.0 +
                         kN4sBeta5 * N4sNeAvg(1) + 1.06e-5));
  EXPECT_NEAR(data.prod(1, kLon0, lat), without_n2d,
              1.0e-9 * std::abs(without_n2d))
      << "n2d 归零之后那一支没跟着消失";
  EXPECT_LT(data.prod(1, kLon0, lat), want_prod_1)
      << "n2d 那一支在 prod 里是负的或为零";
}

// ---------------------------------------------------------------------------
// comp_no（comp_no.F）：NO 的源汇与两条边界条件
// ---------------------------------------------------------------------------

namespace {

// comp_no 只有八个实参，`no` 自己不在其中——它的损失写成 xnmbar 乘速率，而不是
// 乘自己的混合比。数值取 2.0e11/2.5e11 这种两个物种那几组都没用过的组合，为的是
// 「把 xnmbari 当 xnmbar 用」会立刻露出来。n4s 与 n2d 的两个时间层刻意分开铺
// （见下一条用例）。
constexpr double kNoXnmbar = 2.0e11;
constexpr double kNoXnmbari = 2.5e11;
constexpr double kNoO1 = 0.4;
constexpr double kNoO2 = 0.2;
constexpr double kNoN2 = 0.78;
constexpr double kNoO2p = 0.06;
constexpr double kNoN4sItp = 0.02;   // comp_no 读的就是这一份
constexpr double kNoN2dItc = 0.012;   // 而这一份是 itc
constexpr double kNoPoison = 5.0;     // 另一层灌的荒谬值
constexpr double kNoBeta2 = 2.0e-11;
constexpr double kNoBeta3 = 3.0e-13;
constexpr double kNoBeta17 = 1.0e-11;
// nob=4.0e6（cons.F:39）与 rmass_no=30 的乘积除以下界面的 xnmbari。
constexpr double kNoLbcC = -4.0e6 * 30.0 / kNoXnmbari;

[[nodiscard]] double NoBeta1(int k) { return 1.0e-16 * (1.0 + 0.1 * k); }
[[nodiscard]] double NoBeta8(int k) { return 4.0e-12 * (1.0 + 0.1 * k); }
[[nodiscard]] double NoBeta9(int k) { return 1.0e-11 * (1.0 + 0.2 * k); }
[[nodiscard]] double NoBeta9n(int k) { return 1.0e-12 * (1.0 + 0.3 * k); }

// 闭式按 comp_no.F:99-119 独立重述：1/32、1/16、1/30、1/28 与 1/14（n4s 与 n2d
// 的 rmassinv 都是 1/14）、beta6=7.0e-11、rk5=4.4e-10。
[[nodiscard]] double NoProd(const int k) {
  return kNoXnmbar * kNoXnmbar * kNoO2 / 32.0 *
             (NoBeta1(k) * kNoN4sItp / 14.0 + kNoBeta2 * kNoN2dItc / 14.0) +
         kNoXnmbar * kNoXnmbar * kNoXnmbar * kNoBeta17 * kNoO1 / 16.0 *
             kNoN2 / 28.0 * kNoN4sItp / 14.0;
}

[[nodiscard]] double NoLoss(const int k) {
  return -(kNoXnmbar * (kNoBeta3 * kNoN4sItp / 14.0 +
                        7.0e-11 * kNoN2dItc / 14.0)) -
         0.5 * (NoBeta8(k) + NoBeta8(k + 1) + NoBeta9(k) + NoBeta9(k + 1)) -
         4.4e-10 * kNoO2p - 0.5 * (NoBeta9n(k) + NoBeta9n(k + 1));
}

void FillNoInputs(const Grid& grid, State& s, ThermalWorkspace& w) {
  const int nlev = grid.Nlevp1();
  const int itp = s.itp;
  const int itc = s.itc;
  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        s.xnmbar(k, i, j, itp) = kNoXnmbar;
        s.xnmbari(k, i, j, itp) = kNoXnmbari;
        s.o1(k, i, j, itp) = kNoO1;
        s.o2(k, i, j, itp) = kNoO2;
        s.o2p(k, i, j, itp) = kNoO2p;
        s.n2(k, i, j) = kNoN2;
        s.n4s(k, i, j, itp) = kNoN4sItp;
        s.n4s(k, i, j, itc) = kNoPoison;
        s.n2d(k, i, j, itc) = kNoN2dItc;
        s.n2d(k, i, j, itp) = kNoPoison;
        w.beta1(k, i, j) = NoBeta1(k);
        w.beta2(k, i, j) = kNoBeta2;
        w.beta3(k, i, j) = kNoBeta3;
        w.beta8(k, i, j) = NoBeta8(k);
        w.beta9(k, i, j) = NoBeta9(k);
        w.beta9n(k, i, j) = NoBeta9n(k);
        w.beta17(k, i, j) = kNoBeta17;
      }
    }
  }
}

}  // namespace

// 三个结构特点一起判：下边界的 C 是 `-nob*rmass_no/xnmbari`（不是前两个物种那条
// 光化学平衡比值）、产生的两档 xnmbar 幂次（平方与立方）、损失的**三档缩放**
// （乘 xnmbar 的、界面平均不乘密度的、以及单独的 rk5*o2p）。`beta8/beta9/beta9n`
// 都取随 k 变化的值，写成单层值会当场响。
TEST_F(ChemistryTest, CompNOSourcesAndThreeScalingsMatchClosedForm) {
  const int nlev = grid_.Nlevp1();
  FillNoInputs(grid_, *state_, *work_);
  tiegcm::MinorSpeciesData data(grid_, kLon0, kLon1, kLat0, kLat1);
  data.prod.Fill(kSentinel);
  data.loss.Fill(kSentinel);
  data.lbc.Fill(kSentinel);
  for (int i = kLon0; i <= kLon1; ++i) {
    data.ubc(i, kLat0) = kSentinel;
  }

  const int lat = kLat0;
  tiegcm::CompNO(*constants_, *state_, state_->itp, *work_, 1, nlev, kLon0,
                 kLon1, lat, &data);

  ASSERT_LT(NoLoss(1), 0.0) << "损失项必须带 Fortran 的负号";
  ASSERT_NEAR(kNoLbcC, -4.8e-4, 1.0e-16) << "C 的算术先自检一下";
  for (int i = kLon0; i <= kLon1; ++i) {
    for (int k = 1; k <= nlev - 1; ++k) {
      EXPECT_NEAR(data.prod(k, i, lat), NoProd(k), 1.0e-12 * NoProd(k))
          << "k=" << k << " i=" << i << " 的产生不对";
      EXPECT_NEAR(data.loss(k, i, lat), NoLoss(k), 1.0e-12 * std::abs(NoLoss(k)))
          << "k=" << k << " i=" << i << " 的损失不对";
    }
    EXPECT_DOUBLE_EQ(data.prod(nlev, i, lat), kSentinel)
        << "comp_no 写了顶层 prod @i=" << i;
    EXPECT_DOUBLE_EQ(data.loss(nlev, i, lat), kSentinel)
        << "comp_no 写了顶层 loss @i=" << i;
    EXPECT_DOUBLE_EQ(data.lbc(1, i, lat), 0.0) << "A 不是 0 @i=" << i;
    EXPECT_DOUBLE_EQ(data.lbc(2, i, lat), 1.0) << "B 不是 1 @i=" << i;
    EXPECT_NEAR(data.lbc(3, i, lat), kNoLbcC, 1.0e-12 * std::abs(kNoLbcC))
        << "C 不是 -nob*rmass_no/xnmbari @i=" << i;
    EXPECT_DOUBLE_EQ(data.ubc(i, lat), 0.0) << "顶边界不是零 @i=" << i;
  }
}

// **同一个实参表里两种时间层并存**：`n2d` 取 itc（本步 minor_n2d 写的，
// dynamics.F:573），`n4s` 取 itp（上一步的，dynamics.F:572）。把「错的那一层」灌
// 成 5.0（比正确值大两个量级），输出必须一位不动；再把两层各自换成 0，输出必须
// 跟着换。这一条是 comp_no 独有的陷阱——前两个物种都是清一色 itp，顺手照抄就会把
// n2d 读成 itp。
TEST_F(ChemistryTest, CompNOMixesTwoTimeLevelsOnPurpose) {
  const int nlev = grid_.Nlevp1();
  FillNoInputs(grid_, *state_, *work_);
  tiegcm::MinorSpeciesData data(grid_, kLon0, kLon1, kLat0, kLat1);

  const int lat = kLat0;
  const int itp = state_->itp;
  const int itc = state_->itc;
  tiegcm::CompNO(*constants_, *state_, itp, *work_, 1, nlev, kLon0, kLon1, lat,
                 &data);
  const double want_prod = data.prod(1, kLon0, lat);
  const double want_loss = data.loss(1, kLon0, lat);
  ASSERT_NEAR(want_prod, NoProd(1), 1.0e-12 * NoProd(1));

  // 正确那两层再灌一次荒谬值：n4s 的 itc、n2d 的 itp——都该被无视。
  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        state_->n4s(k, i, j, itc) = 9.0;
        state_->n2d(k, i, j, itp) = 9.0;
      }
    }
  }
  data.prod.Fill(kSentinel);
  data.loss.Fill(kSentinel);
  tiegcm::CompNO(*constants_, *state_, itp, *work_, 1, nlev, kLon0, kLon1, lat,
                 &data);
  EXPECT_DOUBLE_EQ(data.prod(1, kLon0, lat), want_prod)
      << "comp_no 读了不该读的那一层（n4s 的 itc 或 n2d 的 itp）";
  EXPECT_DOUBLE_EQ(data.loss(1, kLon0, lat), want_loss)
      << "损失读了不该读的那一层";

  // 正确那两层各自归零：两个方向都必须有反应，否则上面那条「不动」只是因为
  // 它谁都没读。
  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        state_->n2d(k, i, j, itc) = 0.0;
      }
    }
  }
  data.prod.Fill(kSentinel);
  tiegcm::CompNO(*constants_, *state_, itp, *work_, 1, nlev, kLon0, kLon1, lat,
                 &data);
  EXPECT_NE(data.prod(1, kLon0, lat), want_prod) << "itc 的 n2d 归零而产率不动";

  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        state_->n4s(k, i, j, itp) = 0.0;
      }
    }
  }
  data.prod.Fill(kSentinel);
  data.loss.Fill(kSentinel);
  tiegcm::CompNO(*constants_, *state_, itp, *work_, 1, nlev, kLon0, kLon1, lat,
                 &data);
  EXPECT_LT(data.loss(1, kLon0, lat), 0.0) << "损失不再带负号";
  EXPECT_NE(data.loss(1, kLon0, lat), want_loss) << "itp 的 n4s 归零而损失不动";
}

namespace {

// ---- comp_ar / qjnno（WP4-4）----

// alloc_ar（comp_ar.F:111-119）那张表：29 格、0.5 km 一档的 Ar 混合比。测试里
// 独立重述一遍，不引用实现里的那一份。
constexpr double kArTable[] = {
    1.164e-02, 1.074e-02, 9.443e-03, 7.905e-03, 6.342e-03,
    4.927e-03, 3.737e-03, 2.776e-03, 2.017e-03, 1.430e-03,
    9.855e-04, 6.575e-04, 4.229e-04, 2.613e-04, 1.548e-04,
    8.797e-05, 4.806e-05, 2.535e-05, 1.298e-05, 6.488e-06,
    3.184e-06, 1.541e-06, 7.381e-07, 3.511e-07, 1.662e-07,
    7.840e-08, 3.689e-08, 1.733e-08, 7.436e-09};

// qjnno 的输入。β1/β2/β3/β5 都写成随 k 变化，任何把层号接错的写法都会当场响。
constexpr double kQO2 = 0.2;
constexpr double kQO1 = 0.4;
constexpr double kQNo = 1.0e-5;
constexpr double kQN4sItp = 0.02;
constexpr double kQN2dItc = 0.012;
constexpr double kQXnmbar = 2.0e12;
constexpr double kQPoison = 5.0;

[[nodiscard]] double QNe(const int k) { return 1.0e5 * (1.0 + 0.1 * k); }
[[nodiscard]] double QBeta1(const int k) { return 1.5e-11 * (1.0 + 0.1 * k); }
[[nodiscard]] double QBeta2(const int k) { return 6.2e-12 * (1.0 + 0.2 * k); }
[[nodiscard]] double QBeta3(const int k) { return 3.4e-11 * (1.0 + 0.3 * k); }
[[nodiscard]] double QBeta5(const int k) { return 3.6e-10 * (1.0 + 0.4 * k); }

// 闭式按 qjnno.F:36-43 独立重述：evergs=1.602e-12、avo=6.023e23、分子量倒数
// 1/32 1/16 1/30 1/14、五条放热量 1.4/2.68/1.84/2.38/5.63（eV）、β4=7.0e-13、
// β6=7.0e-11。三个开关参数让「某一个输入归零」的变体也能算闭式：ne_scale 只作用
// 在 β5 那一项的电子上。
[[nodiscard]] std::vector<double> DeltaqTable(const int nlev, const double n4s,
                                              const double n2d,
                                              const double ne_scale) {
  std::vector<double> dq(static_cast<std::size_t>(nlev));
  for (int k = 1; k <= nlev - 1; ++k) {
    const double ne_avg = 0.5 * ne_scale * (QNe(k) + QNe(k + 1));
    dq[static_cast<std::size_t>(k)] =
        1.602e-12 * 6.023e23 * kQXnmbar *
        (n4s / 14.0 *
             (QBeta1(k) * kQO2 / 32.0 * 1.4 + QBeta3(k) * kQNo / 30.0 * 2.68) +
         n2d / 14.0 * (QBeta2(k) * kQO2 / 32.0 * 1.84 +
                       7.0e-13 * kQO1 / 16.0 * 2.38 +
                       QBeta5(k) * ne_avg * 2.38 / kQXnmbar +
                       7.0e-11 * kQNo / 30.0 * 5.63));
  }
  return dq;
}

// 由 deltaq 求 qtotal 的增量（qjnno.F:53-65）：内部层是相邻两层的几何平均，1e-20
// 加在**乘积**上；两端不是几何平均，而是 1.5δ-0.5δ_邻的斜率外推。dq 按 Fortran
// 的 1 起下标用（[0] 空着）。
[[nodiscard]] double AdditionAt(const std::vector<double>& dq, const int k,
                                const int nlev) {
  if (k == 1) {
    return 1.5 * dq[1] - 0.5 * dq[2];
  }
  if (k == nlev) {
    return 1.5 * dq[static_cast<std::size_t>(nlev - 1)] -
           0.5 * dq[static_cast<std::size_t>(nlev - 2)];
  }
  const double product =
      dq[static_cast<std::size_t>(k - 1)] * dq[static_cast<std::size_t>(k)];
  return std::sqrt(product < 1.0e-20 ? 1.0e-20 : product);
}

void FillQjnnoInputs(const Grid& grid, State& s, ThermalWorkspace& w) {
  const int nlev = grid.Nlevp1();
  const int itp = s.itp;
  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        s.xnmbar(k, i, j, itp) = kQXnmbar;
        s.o2(k, i, j, itp) = kQO2;
        s.o1(k, i, j, itp) = kQO1;
        s.ne(k, i, j, itp) = QNe(k);
        s.no(k, i, j, itp) = kQNo;
        s.n4s(k, i, j, itp) = kQN4sItp;
        s.n2d(k, i, j, s.itc) = kQN2dItc;
        w.beta1(k, i, j) = QBeta1(k);
        w.beta2(k, i, j) = QBeta2(k);
        w.beta3(k, i, j) = QBeta3(k);
        w.beta5(k, i, j) = QBeta5(k);
      }
    }
  }
}

}  // namespace

// alloc_ar 那条插值（comp_ar.F:121）。一天算例的网格是 zibot=-7、dlev=0.25、
// zitop=7，nlevp1=57，而表是 -7..7 km 上 0.5 km 一档的 29 格——**恰好**把整层
// 覆盖完：奇数层落在表的节点上，偶数层落在两格的正中。log 空间的中点就是几何平均，
// 所以这两类值都能手算。表外一格都不必用到，这条因此同时判的是插值、取 exp、
// 以及表的起止高度对不对（起点差半格，整条廓线就会错一个几何平均）。
TEST_F(ChemistryTest, ArgonProfileHitsTableNodesAndMidpoints) {
  const int nlev = grid_.Nlevp1();
  ASSERT_EQ(nlev, 57)
      << "这条判据假定网格是 zibot=-7、dlev=0.25、zitop=7（表的 29 个节点正好"
         "落在奇数层上）；网格改了就要一并改这里";
  const std::vector<double> profile = tiegcm::ArgonGlcmProfile(grid_);
  ASSERT_EQ(static_cast<int>(profile.size()), nlev);

  for (int idx = 0; idx < 29; ++idx) {
    const int k = 1 + 2 * idx;
    EXPECT_NEAR(grid_.Zpint(k), grid_.Zpint(1) + idx * 0.5, 1.0e-9)
        << "第 " << k << " 层不在表的节点高度上";
    EXPECT_NEAR(profile[static_cast<std::size_t>(k - 1)], kArTable[idx],
                1.0e-12 * kArTable[idx])
        << "k=" << k << " 该直接取表的第 " << idx + 1 << " 格";
    if (idx < 28) {
      const double want =
          std::sqrt(kArTable[idx] * kArTable[idx + 1]);
      EXPECT_NEAR(profile[static_cast<std::size_t>(k)], want,
                  1.0e-12 * want)
          << "k=" << k + 1 << " 是相邻两格的中点，应当是几何平均";
    }
  }
  // 顶层（k=57）就是表的最后一格；整条廓线单调下降。
  EXPECT_NEAR(profile[static_cast<std::size_t>(nlev - 1)], kArTable[28],
              1.0e-12 * kArTable[28]);
  for (int k = 1; k < nlev; ++k) {
    EXPECT_LT(profile[static_cast<std::size_t>(k)],
              profile[static_cast<std::size_t>(k - 1)])
        << "廓线在第 " << k + 1 << " 层不单调";
  }
}

// comp_ar 只有三行算术：lbc=(0,1,-sqrt(g1*g2))、ubc=0、源汇恒为 0。前两格用
// 手造的两格廓线（4 与 9 → C 正好是 -6）判算术与符号，再用真廓线判它接的是
// 前两格。清零是整份的（comp_ar.F:48-49 写的是 `ar_prod = 0.`），顶层也不例外，
// 这一点与 comp_n2d/n4s/no 那种「只写到 lev1-1」不同。
TEST_F(ChemistryTest, CompArWritesTheBoundaryAndZeroesEverySource) {
  const int nlev = grid_.Nlevp1();
  tiegcm::MinorSpeciesData data(grid_, kLon0, kLon1, kLat0, kLat1);
  data.prod.Fill(kSentinel);
  data.loss.Fill(kSentinel);
  data.lbc.Fill(kSentinel);
  for (int i = kLon0; i <= kLon1; ++i) {
    data.ubc(i, kLat0) = kSentinel;
    data.ubc(i, kLat0 + 1) = kSentinel;
  }

  std::vector<double> fake(static_cast<std::size_t>(nlev), 1.0);
  fake[0] = 4.0;
  fake[1] = 9.0;
  const int lat = kLat0;
  tiegcm::CompAR(fake, kLon0, kLon1, lat, &data);

  for (int i = kLon0; i <= kLon1; ++i) {
    EXPECT_DOUBLE_EQ(data.lbc(1, i, lat), 0.0) << "A 不是 0 @i=" << i;
    EXPECT_DOUBLE_EQ(data.lbc(2, i, lat), 1.0) << "B 不是 1 @i=" << i;
    EXPECT_DOUBLE_EQ(data.lbc(3, i, lat), -6.0)
        << "C 不是 -sqrt(ar_glbm(1)*ar_glbm(2)) @i=" << i;
    EXPECT_DOUBLE_EQ(data.ubc(i, lat), 0.0) << "顶边界不是零 @i=" << i;
    for (int k = 1; k <= nlev; ++k) {
      EXPECT_DOUBLE_EQ(data.prod(k, i, lat), 0.0) << "prod 没清零 k=" << k;
      EXPECT_DOUBLE_EQ(data.loss(k, i, lat), 0.0) << "loss 没清零 k=" << k;
    }
    EXPECT_DOUBLE_EQ(data.prod(nlev, i, lat), 0.0)
        << "comp_ar 的清零应当包含顶层 @i=" << i;
  }
  EXPECT_DOUBLE_EQ(data.lbc(3, kLon0, lat + 1), kSentinel)
      << "comp_ar 写了别的纬度";
  EXPECT_DOUBLE_EQ(data.ubc(kLon0, lat + 1), kSentinel)
      << "comp_ar 的 ubc 越界";

  // 真廓线：C = -sqrt(g1*g2)，而 g1、g2 由上一条已经确认是表的第 1、2 格的
  // 节点值与中点几何平均，所以这里连一手 -1.1408e-2 都对得上。
  const std::vector<double> profile = tiegcm::ArgonGlcmProfile(grid_);
  const double want = -std::sqrt(profile[0] * profile[1]);
  data.lbc.Fill(kSentinel);
  tiegcm::CompAR(profile, kLon0, kLon1, lat, &data);
  EXPECT_NEAR(data.lbc(3, kLon0, lat), want, 1.0e-15 * std::abs(want));
  EXPECT_NEAR(data.lbc(3, kLon0, lat), -1.1408e-2, 1.0e-6);
}

// 三个结构点一起判：**累加**而不是覆写（qtotal 先灌一份随 k 变化的底数）、内部层
// 与两端用的是**两套**公式（几何平均 vs 1.5δ-0.5δ_邻）、以及只动被叫到的那一圈
// 纬度。两端那条尤其要紧：Fortran 的 deltaq 只填到 lev1-1，顶层用的是 lev1-1 与
// lev1-2 的外推，写成几何平均就会去读一个从没赋值的 δ(lev1)。
TEST_F(ChemistryTest, NoChemistryHeatingAddsGeometryMeanInteriorAndSlopeEnds) {
  const int nlev = grid_.Nlevp1();
  FillQjnnoInputs(grid_, *state_, *work_);
  const std::vector<double> dq = DeltaqTable(nlev, kQN4sItp, kQN2dItc, 1.0);
  ASSERT_GT(dq[1], 0.0) << "输入填错了：deltaq 全为零，下面什么都判不出来";

  // 底数随 k 变化，写错层号就会露出来；qtotal 的其它纬度保持原样。
  for (int j = kLat0; j <= kLat1 + 1; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        work_->qtotal(k, i, j) = 1.0e7 * (1.0 + 0.37 * k);
      }
    }
  }
  const int lat = kLat0;
  tiegcm::NoChemistryHeating(*constants_, *state_, state_->itp, 1, nlev, kLon0,
                             kLon1, lat, work_.get());

  for (int i = kLon0; i <= kLon1; ++i) {
    for (int k = 1; k <= nlev; ++k) {
      const double base = 1.0e7 * (1.0 + 0.37 * k);
      const double want = AdditionAt(dq, k, nlev);
      EXPECT_NEAR(work_->qtotal(k, i, lat) - base, want, 1.0e-9 * std::abs(want))
          << "k=" << k << " i=" << i << " 加进 qtotal 的数不对";
    }
  }
  // 两端确实用的是另一套式子：若顶层也是几何平均，它会要 δ(lev1)——而那一格从没
  // 被填过，值就是 1.5δ-0.5δ_邻 与 sqrt(δ(lev1-1)·δ(lev1)) 的差别。
  EXPECT_NE(AdditionAt(dq, nlev, nlev), AdditionAt(dq, nlev - 1, nlev))
      << "顶层与内部的公式撞成了一条，判不出差别";
  for (int k = 1; k <= nlev; ++k) {
    const double base = 1.0e7 * (1.0 + 0.37 * k);
    EXPECT_DOUBLE_EQ(work_->qtotal(k, kLon0, lat + 1), base)
        << "qjnno 动了别的纬度 k=" << k;
  }
}

// 时间层：`n2d` 取 itc（dynamics.F:655「from comp_n2d」），`no`/`n4s`/`ne`/`o2`/
// `o1`/`xnmbar` 取 itp（650-656）。先确认基线闭式对得上，再把**不该读**的那几层
// 灌成荒谬值——输出必须逐位不动；然后让 n2d(itc)、n4s(itp)、ne(itp) 各自归零，
// 三条都必须按各自的闭式变。少了后半段，「不动」有可能只是因为谁都没读。
TEST_F(ChemistryTest, NoChemistryHeatingMixesTwoTimeLevelsOnPurpose) {
  const int nlev = grid_.Nlevp1();
  FillQjnnoInputs(grid_, *state_, *work_);
  const int itp = state_->itp;
  const int itc = state_->itc;
  const int lat = kLat0;
  const std::vector<double> dq = DeltaqTable(nlev, kQN4sItp, kQN2dItc, 1.0);

  work_->qtotal.Fill(0.0);
  tiegcm::NoChemistryHeating(*constants_, *state_, itp, 1, nlev, kLon0, kLon1,
                             lat, work_.get());
  ASSERT_NEAR(work_->qtotal(3, kLon0, lat), AdditionAt(dq, 3, nlev),
              1.0e-9 * AdditionAt(dq, 3, nlev))
          << "基线就没对上，后面的比较都不算数";

  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        state_->n2d(k, i, j, itp) = kQPoison;
        state_->n4s(k, i, j, itc) = kQPoison;
        state_->no(k, i, j, itc) = kQPoison;
        state_->ne(k, i, j, itc) = kQPoison;
        state_->o2(k, i, j, itc) = kQPoison;
        state_->o1(k, i, j, itc) = kQPoison;
        state_->xnmbar(k, i, j, itc) = kQPoison;
      }
    }
  }
  work_->qtotal.Fill(0.0);
  tiegcm::NoChemistryHeating(*constants_, *state_, itp, 1, nlev, kLon0, kLon1,
                             lat, work_.get());
  for (int k = 1; k <= nlev; ++k) {
    EXPECT_DOUBLE_EQ(work_->qtotal(k, kLon0, lat), AdditionAt(dq, k, nlev))
        << "读了不该读的那一层 @k=" << k;
  }

  // 三个输入各自归零，闭式跟着换。xnmbar 保留非零值——β5 那一项要除它。
  struct Variant {
    const char* what;
    double n4s;
    double n2d;
    double ne_scale;
  };
  const Variant variants[] = {
      {"n2d(itc)", kQN4sItp, 0.0, 1.0},
      {"n4s(itp)", 0.0, kQN2dItc, 1.0},
      {"ne(itp)", kQN4sItp, kQN2dItc, 0.0},
  };
  for (const Variant& v : variants) {
    for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
      for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
        for (int k = 1; k <= nlev; ++k) {
          state_->n4s(k, i, j, itp) = v.n4s;
          state_->n2d(k, i, j, itc) = v.n2d;
          state_->ne(k, i, j, itp) = v.ne_scale * QNe(k);
        }
      }
    }
    const std::vector<double> want_dq =
        DeltaqTable(nlev, v.n4s, v.n2d, v.ne_scale);
    work_->qtotal.Fill(0.0);
    tiegcm::NoChemistryHeating(*constants_, *state_, itp, 1, nlev, kLon0,
                               kLon1, lat, work_.get());
    bool moved = false;
    for (int k = 1; k <= nlev; ++k) {
      const double want = AdditionAt(want_dq, k, nlev);
      EXPECT_NEAR(work_->qtotal(k, kLon0, lat), want, 1.0e-9 * std::abs(want))
          << v.what << " 归零之后 k=" << k << " 的增量不闭式";
      if (work_->qtotal(k, kLon0, lat) != AdditionAt(dq, k, nlev)) moved = true;
    }
    EXPECT_TRUE(moved) << v.what << " 归零而整列一位不动：这个输入根本没被读";
  }
}

// 全零的 deltaq：内部层加的是**乘积**下限开方后的 sqrt(1e-20)=1e-10，而两端是
// 1.5*0-0.5*0=0。这一条把 qjnno 与 qjion 的钳位口径区分开——后者把 1e-20 加在
// 单项上、两端也走几何平均，所以那里没有「两端恰好不加」这种事。
TEST_F(ChemistryTest, NoChemistryHeatingFloorsInteriorOnly) {
  const int nlev = grid_.Nlevp1();
  FillQjnnoInputs(grid_, *state_, *work_);
  const int itp = state_->itp;
  const int itc = state_->itc;
  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        state_->n4s(k, i, j, itp) = 0.0;
        state_->n2d(k, i, j, itc) = 0.0;
      }
    }
  }
  work_->qtotal.Fill(0.0);
  tiegcm::NoChemistryHeating(*constants_, *state_, itp, 1, nlev, kLon0, kLon1,
                             kLat0, work_.get());
  for (int i = kLon0; i <= kLon1; ++i) {
    EXPECT_DOUBLE_EQ(work_->qtotal(1, i, kLat0), 0.0) << "底边界加了东西";
    EXPECT_DOUBLE_EQ(work_->qtotal(nlev, i, kLat0), 0.0) << "顶边界加了东西";
    for (int k = 2; k <= nlev - 1; ++k) {
      EXPECT_DOUBLE_EQ(work_->qtotal(k, i, kLat0), 1.0e-10)
          << "k=" << k << " 没有落到乘积下限开方之后的 1e-10";
    }
  }
}

namespace {

// ── comp_o2o 的手造气柱 ────────────────────────────────────────────────
// 每一个场与速率都随 k 线性变化、且各条斜率互不相同，所以任何「界面平均写成单层
// 值」「k 接错一格」都会当场响。两个时间层填不同的值：comp_o2o 的实参表清一色取
// itp（dynamics.F:940-948），另一层灌成不可能读数。
// 分子量在下面写成 cons.F:63-64 的字面量（14/16/28/30/32），这样 DerivedConstants
// 里抄错一个数也会响；N(4S) 是 14 而不是 N2 的 28，这一条在 comp_n4s 那边已经记过
// 一次（20 号文档 §6.17）。
constexpr double kO2oPoison = 7.0e7;

[[nodiscard]] double O2oXnmbar(const int k) {
  return 1.0e13 * (1.0 + 0.01 * k);
}
[[nodiscard]] double O2oMbar(const int k) { return 28.0 + 0.1 * k; }
[[nodiscard]] double O2oO1(const int k) { return 0.68 - 0.003 * k; }
[[nodiscard]] double O2oOp(const int k) { return 1.0e-6 * (1.0 + 0.05 * k); }
[[nodiscard]] double O2oNo(const int k) { return 3.0e-7 * (1.0 + 0.02 * k); }
[[nodiscard]] double O2oN4s(const int k) { return 5.0e-8 * (1.0 + 0.03 * k); }
[[nodiscard]] double O2oN2d(const int k) { return 2.0e-9 * (1.0 + 0.04 * k); }
[[nodiscard]] double O2oO2p(const int k) { return 8.0e-7 * (1.0 + 0.06 * k); }
[[nodiscard]] double O2oNe(const int k) { return 1.0e4 * (1.0 + 0.07 * k); }
[[nodiscard]] double O2oN2p() { return 4.0e-8; }
[[nodiscard]] double O2oNplus() { return 6.0e-9; }
[[nodiscard]] double O2oNop() { return 9.0e-8; }
[[nodiscard]] double O2oRj(const int k) { return 2.0e-3 * (1.0 + 0.11 * k); }
[[nodiscard]] double O2oQo2p(const int k) { return 5.0e-4 * (1.0 + 0.12 * k); }
[[nodiscard]] double O2oQop(const int k) { return 3.0e-4 * (1.0 + 0.13 * k); }
[[nodiscard]] double O2oBeta1(const int k) {
  return 1.5e-34 * (1.0 + 0.02 * k);
}
[[nodiscard]] double O2oBeta2(const int k) {
  return 7.4e-11 * (1.0 + 0.03 * k);
}
[[nodiscard]] double O2oBeta3(const int k) {
  return 3.3e-11 * (1.0 + 0.04 * k);
}
[[nodiscard]] double O2oBeta8(const int k) { return 1.0e-8 * (1.0 + 0.05 * k); }
[[nodiscard]] double O2oRa1(const int k) { return 4.0e-7 * (1.0 + 0.06 * k); }
[[nodiscard]] double O2oRa2(const int k) { return 1.4e-7 * (1.0 + 0.07 * k); }
[[nodiscard]] double O2oRk1(const int k) { return 4.0e-11 * (1.0 + 0.08 * k); }
[[nodiscard]] double O2oRk3(const int k) { return 5.0e-4 * (1.0 + 0.09 * k); }
[[nodiscard]] double O2oRkm12(const int k) {
  return 8.0e-18 * (1.0 + 0.10 * k);
}

void FillO2OInputs(const Grid& grid, State& s, ThermalWorkspace& w) {
  const int nlev = grid.Nlevp1();
  const int itp = s.itp;
  const int itc = s.itc;
  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        s.xnmbar(k, i, j, itp) = O2oXnmbar(k);
        s.mbar(k, i, j, itp) = O2oMbar(k);
        s.o1(k, i, j, itp) = O2oO1(k);
        s.op(k, i, j, itp) = O2oOp(k);
        s.no(k, i, j, itp) = O2oNo(k);
        s.n4s(k, i, j, itp) = O2oN4s(k);
        s.n2d(k, i, j, itp) = O2oN2d(k);
        s.o2p(k, i, j, itp) = O2oO2p(k);
        s.ne(k, i, j, itp) = O2oNe(k);
        s.n2p(k, i, j) = O2oN2p();
        s.nplus(k, i, j) = O2oNplus();
        s.nop(k, i, j) = O2oNop();
        // 另一个时间层灌成不可能读数：comp_o2o 一个都不该读。
        s.xnmbar(k, i, j, itc) = kO2oPoison;
        s.mbar(k, i, j, itc) = kO2oPoison;
        s.o1(k, i, j, itc) = kO2oPoison;
        s.op(k, i, j, itc) = kO2oPoison;
        s.no(k, i, j, itc) = kO2oPoison;
        s.n4s(k, i, j, itc) = kO2oPoison;
        s.n2d(k, i, j, itc) = kO2oPoison;
        s.o2p(k, i, j, itc) = kO2oPoison;
        s.ne(k, i, j, itc) = kO2oPoison;
        w.rj(k, i, j) = O2oRj(k);
        w.qo2p(k, i, j) = O2oQo2p(k);
        w.qop(k, i, j) = O2oQop(k);
        w.beta1(k, i, j) = O2oBeta1(k);
        w.beta2(k, i, j) = O2oBeta2(k);
        w.beta3(k, i, j) = O2oBeta3(k);
        w.beta8(k, i, j) = O2oBeta8(k);
        w.ra1(k, i, j) = O2oRa1(k);
        w.ra2(k, i, j) = O2oRa2(k);
        w.rk1(k, i, j) = O2oRk1(k);
        w.rk3(k, i, j) = O2oRk3(k);
        w.rkm12(k, i, j) = O2oRkm12(k);
      }
    }
  }
}

// 主成分那六格 fs 的独立重述（comp_o2o.F:75-136）。`variant` 是**故意做错**的几
// 种抄法，每一种都对应一处只有读源码才看得见的地方：
//   0 Fortran 原样
//   1 rj/qo2p/qop/beta8 四条界面平均全取单层值 k
//   2 体复合里的电子密度取算术平均，而不是 sqrt(ne(k)*ne(k+1))
//   3 分子量取错：N(4S) 当成 28、NO 当成 16
//   4 beta8 那条丢掉 xnmbar 因子
struct O2oFs {
  double f11, f12, f21, f22, f10, f20;  // fs(行,·,列)，行 1=O2 2=O，列 1/2/0
};

[[nodiscard]] O2oFs O2oClosedForm(const int k, const int variant) {
  const double xn = O2oXnmbar(k);
  const double mbar = O2oMbar(k);
  const double o1 = O2oO1(k);
  const double op = O2oOp(k);
  const double no = O2oNo(k);
  const double n4s = O2oN4s(k);
  const double n2d = O2oN2d(k);
  const double o2p = O2oO2p(k);
  const double n2p = O2oN2p();
  const double nplus = O2oNplus();
  const double nop = O2oNop();
  const double rmass_n4s = variant == 3 ? 28.0 : 14.0;
  const double rmass_no = variant == 3 ? 16.0 : 30.0;
  const double rmass_n2d = 14.0;
  const int kn = variant == 1 ? k : k + 1;
  const double rji = 0.5 * (O2oRj(k) + O2oRj(kn));
  const double qo2pi = 0.5 * (O2oQo2p(k) + O2oQo2p(kn));
  const double qopi = 0.5 * (O2oQop(k) + O2oQop(kn));
  const double beta8i = 0.5 * (O2oBeta8(k) + O2oBeta8(kn));
  const double ne_term = variant == 2 ? 0.5 * (O2oNe(k) + O2oNe(k + 1))
                                      : std::sqrt(O2oNe(k) * O2oNe(k + 1));
  const double beta8_factor = variant == 4 ? 1.0 : xn;

  const double pox1 =
      xn * xn *
          (O2oBeta3(k) * n4s / rmass_n4s * no / rmass_no +
           tiegcm::kBeta6 * n2d / rmass_n2d * no / rmass_no) +
      beta8i * no / rmass_no * beta8_factor +
      xn * (tiegcm::kRk4 * o2p * n4s / rmass_n4s +
            tiegcm::kRk10 * op * n2d / rmass_n2d) +
      (O2oRa1(k) * nop + 2.0 * O2oRa2(k) * o2p) * ne_term;
  const double pox2 =
      xn * (O2oBeta1(k) * n4s / rmass_n4s + O2oBeta2(k) * n2d / rmass_n2d) +
      O2oRk1(k) * op + tiegcm::kRk7 * nplus + 2.0 * rji;
  const double lox1 = 2.0 * O2oRkm12(k) * xn / mbar;
  const double lox2 = O2oRk3(k) * n2p + tiegcm::kRk8 * nplus;
  const double po21 = O2oRkm12(k) * xn / mbar;
  const double po23 = tiegcm::kRk5 * no / rmass_no * o2p * xn;
  const double lo21 =
      xn * (O2oBeta1(k) * n4s / rmass_n4s + O2oBeta2(k) * n2d / rmass_n2d) +
      O2oRk1(k) * op + (tiegcm::kRk6 + tiegcm::kRk7) * nplus +
      tiegcm::kRk9 * n2p + rji;
  return {/*f11=*/-lo21,
          /*f12=*/xn * po21 * o1 * (1.0 / 16.0) * 32.0 * (1.0 / 16.0),
          /*f21=*/pox2 * 16.0 * (1.0 / 32.0),
          /*f22=*/-lox2 - lox1 * o1 * (1.0 / 16.0) * xn,
          /*f10=*/(po23 - qo2pi) * 32.0 / xn,
          /*f20=*/(pox1 - qopi) * 16.0 / xn};
}

// 两份 fs 逐位相同。Field 在这个测试里没有现成的整体比对（ExpectBitwiseEqual 住在
// test_temperature.cc），而 fs 的形状是 (isp, k, i, m, lat) 五下标，所以在这里重
// 写一遍四下标的版本。
void ExpectFsBitwiseEqual(const char* what, const tiegcm::MajorChemistry& a,
                          const tiegcm::MajorChemistry& b) {
  for (int isp = 1; isp <= 3; ++isp) {
    const tiegcm::Field<4>& ra = a.row(isp);
    const tiegcm::Field<4>& rb = b.row(isp);
    ASSERT_EQ(ra.Origin(), rb.Origin()) << what << " isp=" << isp;
    ASSERT_EQ(ra.Extent(), rb.Extent()) << what << " isp=" << isp;
    const std::array<int, 4> first = ra.Origin();
    const std::array<std::size_t, 4> extent = ra.Extent();
    for (std::size_t lat = 0; lat < extent[3]; ++lat) {
      for (std::size_t m = 0; m < extent[2]; ++m) {
        for (std::size_t i = 0; i < extent[1]; ++i) {
          for (std::size_t k = 0; k < extent[0]; ++k) {
            const int kk = static_cast<int>(first[0] + k);
            const int ii = static_cast<int>(first[1] + i);
            const int mm = static_cast<int>(first[2] + m);
            const int jj = static_cast<int>(first[3] + lat);
            ASSERT_EQ(ra(kk, ii, mm, jj), rb(kk, ii, mm, jj))
                << what << " 在 isp=" << isp << " (k,i,m,lat)=(" << kk << ','
                << ii << ',' << mm << ',' << jj << ") 不逐位一致";
          }
        }
      }
    }
  }
}

}  // namespace

// 六格写值对闭式，He 的那六格必须是**被写进去的 0**（先把整份灌成哨兵，写完再看：
// 留哨兵就说明核没写它，而那六句正是 comp_o2o.F:130-136 的全部作用）。顶层
// k=nlev 一格都不许动——Fortran 的 k 循环上界是 lev1-1，comp 也只读到 lev1-1。
TEST_F(ChemistryTest, CompO2oMatrixMatchesClosedFormAndZeroesHelium) {
  const int nlev = grid_.Nlevp1();
  FillO2OInputs(grid_, *state_, *work_);
  tiegcm::MajorChemistry fs(grid_, kLon0, kLon1, kLat0, kLat1);
  for (int isp = 1; isp <= 3; ++isp) {
    fs.row(isp).Fill(kSentinel);
  }

  const int lat = kLat0;
  tiegcm::CompO2O(*constants_, *state_, state_->itp, *work_, 1, nlev, kLon0,
                  kLon1, lat, &fs);

  // 自检：闭式本身不能是零或哨兵，否则「对上了」没有内容。
  const O2oFs check = O2oClosedForm(10, 0);
  ASSERT_NE(check.f11, 0.0);
  ASSERT_NE(check.f20, 0.0);
  ASSERT_NE(check.f10, kSentinel);

  for (int i = kLon0; i <= kLon1; ++i) {
    for (int k = 1; k <= nlev - 1; ++k) {
      const O2oFs want = O2oClosedForm(k, 0);
      EXPECT_DOUBLE_EQ(fs.at(1, k, i, 1, lat), want.f11) << "k=" << k;
      EXPECT_DOUBLE_EQ(fs.at(1, k, i, 2, lat), want.f12) << "k=" << k;
      EXPECT_DOUBLE_EQ(fs.at(2, k, i, 1, lat), want.f21) << "k=" << k;
      EXPECT_DOUBLE_EQ(fs.at(2, k, i, 2, lat), want.f22) << "k=" << k;
      EXPECT_DOUBLE_EQ(fs.at(1, k, i, 0, lat), want.f10) << "k=" << k;
      EXPECT_DOUBLE_EQ(fs.at(2, k, i, 0, lat), want.f20) << "k=" << k;
      for (int m = 0; m <= 3; ++m) {
        EXPECT_DOUBLE_EQ(fs.at(3, k, i, m, lat), 0.0)
            << "k=" << k << " m=" << m << "：He 那一行被硬编码为 0";
      }
      for (int isp = 1; isp <= 2; ++isp) {
        EXPECT_DOUBLE_EQ(fs.at(isp, k, i, 3, lat), 0.0)
            << "k=" << k << "：He 那一列被硬编码为 0";
      }
    }
    for (int isp = 1; isp <= 3; ++isp) {
      for (int m = 0; m <= 3; ++m) {
        EXPECT_DOUBLE_EQ(fs.at(isp, nlev, i, m, lat), kSentinel)
            << "comp_o2o 写了顶层 isp=" << isp << " m=" << m;
      }
    }
  }
}

// 界面平均的两种口径要分开判：速率四条（rj/qo2p/qop/beta8）是算术平均，而体复合里
// 的电子密度是**几何**平均 sqrt(ne(k)*ne(k+1))（comp_o2o.F:87）。「顺手把 ne 也平均
// 一下」与「忘了平均、直接取单层」在这份文件里是两种不同的错法，所以两种都要能被抓
// 到，而正确的闭式必须逐位相同。
TEST_F(ChemistryTest, CompO2oAveragesInterfacesArithmeticallyForRates) {
  const int nlev = grid_.Nlevp1();
  FillO2OInputs(grid_, *state_, *work_);
  tiegcm::MajorChemistry fs(grid_, kLon0, kLon1, kLat0, kLat1);
  const int lat = kLat0;
  tiegcm::CompO2O(*constants_, *state_, state_->itp, *work_, 1, nlev, kLon0,
                  kLon1, lat, &fs);

  // 先自证两种错法在这组气柱上真的与正解不同，否则下面的比对会因为「谁都一样」
  // 而永远通过。
  ASSERT_NE(O2oClosedForm(10, 0).f21, O2oClosedForm(10, 1).f21)
      << "单层速率与界面平均在这组值上分不出来，换值";
  ASSERT_NE(O2oClosedForm(10, 0).f20, O2oClosedForm(10, 2).f20)
      << "算术与几何平均的电子项分不出来，换值";

  for (int i = kLon0; i <= kLon1; ++i) {
    for (int k = 1; k <= nlev - 1; ++k) {
      const O2oFs right = O2oClosedForm(k, 0);
      const O2oFs single = O2oClosedForm(k, 1);
      const O2oFs arith = O2oClosedForm(k, 2);
      EXPECT_DOUBLE_EQ(fs.at(2, k, i, 1, lat), right.f21) << "k=" << k;
      EXPECT_DOUBLE_EQ(fs.at(2, k, i, 0, lat), right.f20) << "k=" << k;
      // 单层速率进的是 pox2/lo21（rji）、lo22/lox3（qo2pi/qopi）与 pox1（beta8）。
      if (fs.at(2, k, i, 1, lat) == single.f21) {
        FAIL() << "k=" << k << " 的 pox2 用的是单层速率，不是界面平均";
      }
      // 电子项只进 pox1 ⇒ 只有 f20 会动。
      if (fs.at(2, k, i, 0, lat) == arith.f20) {
        FAIL() << "k=" << k << " 的电子密度是算术平均，不是 sqrt(ne*ne_next)";
      }
    }
  }
}

// 三处分子量与 beta8 的密度因子：N(4S) 的 14 容易被「顺手修成」N2 的 28，NO 的 30
// 同理，而 beta8 那条是唯一乘 xnmbar 的界面平均项（comp_o2o.F:84-85）。这三种错法
// 都会改数，正解必须逐位相同。
TEST_F(ChemistryTest, CompO2oUsesTheConsMolarMassesAndKeepsXnmbarOnBeta8) {
  const int nlev = grid_.Nlevp1();
  FillO2OInputs(grid_, *state_, *work_);
  tiegcm::MajorChemistry fs(grid_, kLon0, kLon1, kLat0, kLat1);
  const int lat = kLat0;
  tiegcm::CompO2O(*constants_, *state_, state_->itp, *work_, 1, nlev, kLon0,
                  kLon1, lat, &fs);

  ASSERT_NE(O2oClosedForm(10, 0).f20, O2oClosedForm(10, 3).f20)
      << "分子量取错在这一格分不出来，换值";
  ASSERT_NE(O2oClosedForm(10, 0).f20, O2oClosedForm(10, 4).f20)
      << "丢掉 beta8 的 xnmbar 因子分不出来，换值";

  for (int i = kLon0; i <= kLon1; ++i) {
    for (int k = 1; k <= nlev - 1; ++k) {
      const O2oFs right = O2oClosedForm(k, 0);
      const O2oFs wrong_mass = O2oClosedForm(k, 3);
      const O2oFs no_xn = O2oClosedForm(k, 4);
      EXPECT_DOUBLE_EQ(fs.at(1, k, i, 0, lat), right.f10) << "k=" << k;
      EXPECT_DOUBLE_EQ(fs.at(2, k, i, 0, lat), right.f20) << "k=" << k;
      if (fs.at(2, k, i, 0, lat) == wrong_mass.f20) {
        FAIL() << "k=" << k << " 的分子量与 cons.F:63-64 不符（N4S=14、NO=30）";
      }
      if (fs.at(2, k, i, 0, lat) == no_xn.f20) {
        FAIL() << "k=" << k << " 的 beta8 项丢了 xnmbar 因子";
      }
    }
  }
}

// 只读给定的那一个时间层。Fortran 十二个带时间维的实参在 dynamics.F:940-948 全取
// itp——连 elden 本步刚写过 itc 的 o2p 也是 itp，这与隔壁 comp_no 的混层不同。所以
// 先把 itc 从哨兵换成一组「看着完全合理」的值（itp 那份照抄），fs 必须逐位不动；
// 再把 itp 的 ne 归零，必须有格子跟着动，否则前一句只是「谁都没读」。
TEST_F(ChemistryTest, CompO2oReadsOnlyTheGivenTimeLevel) {
  const int nlev = grid_.Nlevp1();
  FillO2OInputs(grid_, *state_, *work_);
  const int lat = kLat0;
  const int itp = state_->itp;
  const int itc = state_->itc;
  tiegcm::MajorChemistry base(grid_, kLon0, kLon1, kLat0, kLat1);
  tiegcm::CompO2O(*constants_, *state_, itp, *work_, 1, nlev, kLon0, kLon1, lat,
                  &base);

  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        state_->xnmbar(k, i, j, itc) = O2oXnmbar(k);
        state_->mbar(k, i, j, itc) = O2oMbar(k);
        state_->o1(k, i, j, itc) = O2oO1(k);
        state_->op(k, i, j, itc) = O2oOp(k);
        state_->no(k, i, j, itc) = O2oNo(k);
        state_->n4s(k, i, j, itc) = O2oN4s(k);
        state_->n2d(k, i, j, itc) = O2oN2d(k);
        state_->o2p(k, i, j, itc) = O2oO2p(k);
        state_->ne(k, i, j, itc) = O2oNe(k);
      }
    }
  }
  tiegcm::MajorChemistry other(grid_, kLon0, kLon1, kLat0, kLat1);
  tiegcm::CompO2O(*constants_, *state_, itp, *work_, 1, nlev, kLon0, kLon1, lat,
                  &other);
  ExpectFsBitwiseEqual("itc 换成 itp 的那一份", base, other);

  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        state_->ne(k, i, j, itp) = 0.0;
      }
    }
  }
  tiegcm::MajorChemistry zeroed(grid_, kLon0, kLon1, kLat0, kLat1);
  tiegcm::CompO2O(*constants_, *state_, itp, *work_, 1, nlev, kLon0, kLon1, lat,
                  &zeroed);
  bool moved = false;
  for (int k = 1; k <= nlev - 1; ++k) {
    moved |= zeroed.at(2, k, kLon0, 0, lat) != base.at(2, k, kLon0, 0, lat);
  }
  EXPECT_TRUE(moved) << "itp 的电子密度归零而 f20 一位不动：它没被读";
}

// comp_o2o 在 Fortran 里是逐纬度调用的（dynamics.F:938-953），fs 的最后一个下标就是
// lat，而它的分配范围也只有 lat0:lat1（chemrates.F:154 同理，没有纬度晕区）。所以
// 「只写自己那条纬」是可观测的：把三条纬全灌成哨兵，只调 lat0，lat1/lat2 必须还是
// 哨兵。同时整条经度都要写——经度范围写窄了不会报错，只会让邻任务读到旧值。
TEST_F(ChemistryTest, CompO2oWritesOnlyItsOwnLatitudeAndTheWholeLongitude) {
  const int nlev = grid_.Nlevp1();
  FillO2OInputs(grid_, *state_, *work_);
  tiegcm::MajorChemistry fs(grid_, kLon0, kLon1, kLat0, kLat1);
  for (int isp = 1; isp <= 3; ++isp) {
    fs.row(isp).Fill(kSentinel);
  }
  // 分配范围本身就该挡住越界写：这里把它也判住。
  ASSERT_EQ(fs.row(1).Origin()[3], kLat0);
  ASSERT_EQ(static_cast<int>(fs.row(1).Extent()[3]), kLat1 - kLat0 + 1);

  const int lat = kLat0;
  tiegcm::CompO2O(*constants_, *state_, state_->itp, *work_, 1, nlev, kLon0,
                  kLon1, lat, &fs);

  for (int i = kLon0; i <= kLon1; ++i) {
    EXPECT_NE(fs.at(1, 1, i, 1, lat), kSentinel)
        << "i=" << i << " 这一列没写：经度范围错了";
  }
  for (int j = kLat0 + 1; j <= kLat1; ++j) {
    for (int i = kLon0; i <= kLon1; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        EXPECT_DOUBLE_EQ(fs.at(1, k, i, 1, j), kSentinel) << "写了邻纬 j=" << j;
        EXPECT_DOUBLE_EQ(fs.at(2, k, i, 0, j), kSentinel) << "写了邻纬 j=" << j;
      }
    }
  }
}

TEST_F(ChemistryTest, JoulefacScalesNeutralHeatingLinearly) {
  const int nlev = grid_.Nlevp1();
  const int t = state_->itp;
  work_->qji_tn.Fill(0.0);
  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        state_->ui(k, i, j) = 0.0;
        state_->vi(k, i, j) = 0.0;
        state_->wi(k, i, j) = 0.0;
        state_->un(k, i, j, t) = 1.0e4;
        state_->vn(k, i, j, t) = 0.0;
        state_->omega(k, i, j, t) = 0.0;
        state_->scht(k, i, j, t) = 1.0e6;
        state_->lam1(k, i, j) = 1.0e-4;
      }
    }
  }
  std::vector<std::vector<double>> out;
  for (const double fac : {1.5, 3.0}) {
    for (int lat = kLat0; lat <= kLat1; ++lat) {
      tiegcm::JouleHeatingNeutral(*state_, t, 1, nlev, kLon0, kLon1, lat, fac,
                                  work_.get());
    }
    std::vector<double> column;
    for (int k = 1; k <= nlev - 1; ++k) {
      column.push_back(work_->qji_tn(k, kLon0, kLat0));
    }
    out.push_back(std::move(column));
  }
  ASSERT_EQ(out[0].size(), out[1].size());
  ASSERT_FALSE(out[0].empty());
  for (std::size_t n = 0; n < out[0].size(); ++n) {
    EXPECT_DOUBLE_EQ(out[1][n], 2.0 * out[0][n])
        << "第 " << n << " 点没翻倍：joulefac 没进乘法";
  }
}

}  // namespace

// duff 开关（chemrates.F:261）：N(2D)+O2->NO+O 的 beta2 取常数 5.0e-12
// 还是 Duff et al.(2003) 的 6.2e-12*T/300。期望值手算，不是从实现里抄的。
TEST_F(ChemistryTest, DuffSwitchSelectsBeta2Rate) {
  for (int k = 1; k <= grid_.Nlevp1(); ++k) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      state_->tn(k, i, kLat0, state_->itp) = 300.0;
      state_->te(k, i, kLat0, state_->itp) = 1000.0;
    }
  }
  // duff=false：常数（与 Fortran 缺省一致）。
  tiegcm::ChemRatesTdep(*state_, state_->itp, 1, grid_.Nlevp1(), kLon0, kLon1,
                        kLat0, 70.0, 1.0, false, work_.get());
  EXPECT_DOUBLE_EQ(work_->beta2(3, kLon0, kLat0), 5.0e-12);
  // duff=true：tn=300 时数学上等于 6.2e-12；tn=600 时等于 1.24e-11。
  // DOUBLE_EQ（容忍几个 ULP），不要逐位——这是手算期望，不是逐位复述。
  for (int k = 1; k <= grid_.Nlevp1(); ++k) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      state_->tn(k, i, kLat0, state_->itp) = 600.0;
    }
  }
  tiegcm::ChemRatesTdep(*state_, state_->itp, 1, grid_.Nlevp1(), kLon0, kLon1,
                        kLat0, 70.0, 1.0, true, work_.get());
  EXPECT_DOUBLE_EQ(work_->beta2(3, kLon0, kLat0), 1.24e-11);
  for (int k = 1; k <= grid_.Nlevp1(); ++k) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      state_->tn(k, i, kLat0, state_->itp) = 300.0;
    }
  }
  tiegcm::ChemRatesTdep(*state_, state_->itp, 1, grid_.Nlevp1(), kLon0, kLon1,
                        kLat0, 70.0, 1.0, true, work_.get());
  EXPECT_DOUBLE_EQ(work_->beta2(5, kLon0 + 1, kLat0), 6.2e-12);
}

// joulefac 是 qji_tn 的线性乘子（qjoule.F:137-160；GAMERA 构建恒为 1.0，
// 其它构建走 namelist）：同一输入下 joulefac 加倍，输出必须逐位翻倍。

// vmath 批量超越函数的 ULP 契约（libmvec 4 路 AVX2，算法与标量不同）：
// 与标量版差几个 ULP（上界 16），且扫一片输入至少有一处不同（证明走的是向量
// 路径，不是被优化掉的死代码）。调用方（diff_fac 的 PowC4、vni 的 Log10_4）
// 的尾巴走标量，由代码结构保证，这里只管 4-wide 核。生产影响面见 20 号 §6.111
//（ExpNeg4）与本次的 diff_fac/vni 批量。
TEST(ChemistryVmath, PowC4MatchesScalarWithinFewUlp) {
  long worst = 0;
  for (double c : {1.75, 0.75, -0.25, 0.5, 2.0}) {
    for (int s = 0; s < 200; ++s) {
      const double base = 0.3 + 2.7 * s / 199.0;
      const double x[4] = {base, base * 1.01, base * 0.99, base * 1.001};
      double y[4];
      tiegcm::PowC4(x, c, y);
      for (int t = 0; t < 4; ++t) {
        const double ref = std::pow(x[t], c);
        const auto ia = std::bit_cast<std::int64_t>(y[t]);
        const auto ib = std::bit_cast<std::int64_t>(ref);
        worst = std::max(worst, std::labs(ia - ib));
      }
    }
  }
  EXPECT_LE(worst, 16);
  EXPECT_GE(worst, 1);
}

TEST(ChemistryVmath, Log10BatchesWithinFewUlp) {
  long worst = 0;
  for (int s = 0; s < 200; ++s) {
    const double base = 50.0 + 2000.0 * s / 199.0;
    const double x[4] = {base, base * 1.01, base * 0.99, base * 1.001};
    double y[4];
    tiegcm::Log10_4(x, y);
    for (int t = 0; t < 4; ++t) {
      const double ref = std::log10(x[t]);
      const auto ia = std::bit_cast<std::int64_t>(y[t]);
      const auto ib = std::bit_cast<std::int64_t>(ref);
      worst = std::max(worst, std::labs(ia - ib));
    }
  }
  EXPECT_LE(worst, 16);
  EXPECT_GE(worst, 1);
}
