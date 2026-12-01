// ComputeIonDrag 的逐纬度编排（lamdas 接线，dynamics.F:418-441）。
// 内核 lamdas 本身由 test_conductivity 检验，这里只管接线：模型经度到磁点列的
// 换算、写回的下标范围与全层/半层约定、时间层级、次要离子确实进了输入。
// 与 Fortran 的逐点对拍在 test_fortran_reference。
#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

#include "conductivity.h"
#include "grid.h"
#include "ion_drag.h"
#include "mag_setup.h"
#include "magfield.h"
#include "state.h"
#include "test_data.h"

namespace {

using tiegcm::testing::CachedMagField;
using tiegcm::testing::LoadOneDayGrid;

// 没被请求的格子先填上这个哨兵：它不可能由 lamdas 产生（电导率与拖曳系数的
// 量级在 1e-20..1e7），所以事后还是哨兵就等于「没写过」。
constexpr double kSentinel = 1.0e99;

// lamdas.F 的阿伏伽德罗常数。
constexpr double kAvo = 6.023e23;

constexpr int kLon0 = 5;
constexpr int kLon1 = 12;
constexpr int kLat0 = 30;
constexpr int kLat1 = 36;

// 半层电导率到 lamdaNtmp 的比例（lamdas.F:302-309）：
// lamdaNtmp = sigma*(1e-4*B)^2*Avo/(1e3*xnmbar)。
[[nodiscard]] double LamdaFactor(const double bmod2, const double xnmbar) {
  const double tesla = 1.0e-4 * bmod2;
  return tesla * tesla * kAvo / (1.0e3 * xnmbar);
}

class IonDragTest : public ::testing::Test {
 protected:
  void SetUp() override {
    auto grid = LoadOneDayGrid();
    if (!grid) {
      GTEST_SKIP() << "缺一天算例配置：" << grid.error();
    }
    grid_ = *grid;
    const auto& magnetic = CachedMagField(grid_, 2002.0 + 81.0 / 366.0);
    if (!magnetic) {
      GTEST_SKIP() << "磁几何装配失败：" << magnetic.error();
    }
    mag_ = *magnetic;
    state_ = std::make_unique<tiegcm::State>(grid_, kLon0, kLon1, kLat0, kLat1);
    FillAtmosphere();
  }

  // 随 k、i 都变化的合成大气，这样任何把 k 或 i 接错的写回都会露出来。
  // 两个时间层都填，且数值不同（时间层级那条用例要用）。
  void FillAtmosphere() {
    const int nlev = grid_.Nlevp1();
    for (int t = 0; t < 2; ++t) {
      for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
        for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
          const double o2 = 0.20;
          const double o1 = 0.05 + 0.001 * (i - kLon0);
          const double he = 0.01;
          const double n2 = 1.0 - o2 - o1 - he;
          const double mbar =
              1.0 / (o2 / 32.0 + o1 / 16.0 + he / 4.0 + n2 / 28.0);
          for (int k = 1; k <= nlev; ++k) {
            const double ntot = 1.0e13 * std::exp(-0.20 * (k - 1));
            const double tn = 200.0 + 3.0 * k + 0.4 * i + 7.0 * t;
            (*state_).tn(k, i, j, t) = tn;
            (*state_).ti(k, i, j, t) = 0.9 * tn;
            (*state_).te(k, i, j, t) = 600.0 + 8.0 * k + 11.0 * t;
            (*state_).o2(k, i, j, t) = o2;
            (*state_).o1(k, i, j, t) = o1;
            (*state_).he(k, i, j, t) = he;
            (*state_).xnmbar(k, i, j, t) = ntot * mbar;
            (*state_).op(k, i, j, t) = 5.0e3 + 1.0e3 * k;
            (*state_).o2p(k, i, j, t) = 2.0e4 * std::exp(-0.08 * (k - 1));
          }
          // n2 与次要离子、电场都没有时间维。
          for (int k = 1; k <= nlev; ++k) {
            (*state_).n2(k, i, j) = n2;
            (*state_).nplus(k, i, j) = 0.0;
            (*state_).n2p(k, i, j) = 0.0;
            (*state_).nop(k, i, j) = 0.0;
            (*state_).etot(k, i, j) = 0.0;
          }
        }
      }
    }
  }

  void Run(const int time_level, const double colfac = 1.5) {
    tiegcm::ComputeIonDrag(grid_, *state_, time_level, kLon0, kLon1, kLat0,
                           kLat1, mag_, colfac, state_.get());
  }

  [[nodiscard]] double Bmod2(const int i, const int j) const {
    return mag_.bmod2[mag_.Idx(tiegcm::InteriorLon(i, mag_.nlon), j)];
  }

  // lamdas.F:143-152 的倾角截断与旋转因子，独立按 MagFieldDerived 现算。
  void Rotation(const int i, const int j, double* rot_xx, double* rot_yy,
                double* rot_xy, double* sin_dip) const {
    const std::size_t x = mag_.Idx(tiegcm::InteriorLon(i, mag_.nlon), j);
    const double dipmin = tiegcm::DipminFromNlat(mag_.nlat);
    const double dm = mag_.dipmag[x];
    const double dip = std::fabs(dm) >= dipmin ? dm : std::copysign(dipmin, dm);
    const double snd = mag_.sndec[x], csd = mag_.csdec[x];
    const double sd = std::sin(dip);
    *sin_dip = sd;
    *rot_xx = csd * csd + sd * sd * mag_.sn2dec[x];
    *rot_yy = mag_.sn2dec[x] + sd * sd * csd * csd;
    *rot_xy = std::cos(dip) * std::cos(dip) * snd * csd;
  }

  tiegcm::Grid grid_;
  tiegcm::MagFieldDerived mag_;
  std::unique_ptr<tiegcm::State> state_;
};

// magdyn 把内点列存在模型经度 i+2 上，两端各两个周期点。独立参照是按经度取模，
// 与 Fortran 的下标推导无关。
TEST(IonDragMapping, ModelLongitudeWrapsLikeTheGeographicGrid) {
  const int nlon = 144;
  for (int i = 1; i <= nlon + 4; ++i) {
    const int wrapped = ((i - 3) % nlon + nlon) % nlon + 1;
    EXPECT_EQ(tiegcm::InteriorLon(i, nlon), wrapped) << "模型经度 " << i;
  }
}

// 只写请求的 (k,i,j)：±2 晕区一个字节都不动，电导率止于半层，拖曳系数铺满全层。
TEST_F(IonDragTest, WritesOnlyTheRequestedBox) {
  const int nlev = grid_.Nlevp1();
  std::vector<tiegcm::Field<3>*> outputs = {
      &state_->ped, &state_->hall, &state_->lam1, &state_->lxx,
      &state_->lyy, &state_->lxy,  &state_->lyx};
  for (tiegcm::Field<3>* field : outputs) {
    for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
      for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
        for (int k = 1; k <= nlev; ++k) {
          (*field)(k, i, j) = kSentinel;
        }
      }
    }
  }

  Run(state_->itp);

  for (tiegcm::Field<3>* field : outputs) {
    // 经度与纬度的 ±2 晕区：lamdas 只循环 lon0:lon1、lat0:lat1。
    for (int k = 1; k <= nlev; ++k) {
      for (int i : {kLon0 - 2, kLon0 - 1, kLon1 + 1, kLon1 + 2}) {
        for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
          EXPECT_DOUBLE_EQ((*field)(k, i, j), kSentinel)
              << "晕区被写过 @k=" << k << " i=" << i << " j=" << j;
        }
      }
      for (int i = kLon0; i <= kLon1; ++i) {
        for (int j : {kLat0 - 2, kLat0 - 1, kLat1 + 1, kLat1 + 2}) {
          EXPECT_DOUBLE_EQ((*field)(k, i, j), kSentinel)
              << "纬度晕区被写过 @k=" << k << " i=" << i << " j=" << j;
        }
      }
    }
    const bool conductivities = field == &state_->ped || field == &state_->hall;
    for (int j = kLat0; j <= kLat1; ++j) {
      for (int i = kLon0; i <= kLon1; ++i) {
        // 电导率在半层上定义：Fortran 的 sigma_ped 只算到 lev1-1。
        if (conductivities) {
          EXPECT_DOUBLE_EQ((*field)(nlev, i, j), kSentinel)
              << "顶层电导率不该写 @i=" << i << " j=" << j;
          for (int k = 1; k < nlev; ++k) {
            EXPECT_NE((*field)(k, i, j), kSentinel)
                << "半层电导率没写 @k=" << k;
            EXPECT_TRUE(std::isfinite((*field)(k, i, j)));
          }
        } else {
          for (int k = 1; k <= nlev; ++k) {
            EXPECT_NE((*field)(k, i, j), kSentinel) << "全层拖曳没写 @k=" << k;
            EXPECT_TRUE(std::isfinite((*field)(k, i, j)));
          }
        }
      }
    }
  }
}

// 全层量由半层电导率插值而来（lamdas.F:320-337），四个旋转后的系数也都由
// lamda1/lamda2 组合而来。这里完全按 State 里已经写回的 ped/hall 与磁场重新
// 算一遍，所以接错 k、接错 i、或旋转因子用错列都会直接露出来。
TEST_F(IonDragTest, FullLevelsComeFromTheHalfLevelConductivities) {
  const int nlev = grid_.Nlevp1();
  Run(state_->itp);
  // 顶层电导率没写，插值关系只在 k=2..nlev-1 的半层对可核。
  for (int j = kLat0; j <= kLat1; ++j) {
    for (int i = kLon0; i <= kLon1; ++i) {
      double rot_xx = 0.0, rot_yy = 0.0, rot_xy = 0.0, sin_dip = 0.0;
      Rotation(i, j, &rot_xx, &rot_yy, &rot_xy, &sin_dip);
      for (int k = 2; k < nlev; ++k) {
        const double bmod2 = Bmod2(i, j);
        const double lower =
            LamdaFactor(bmod2, state_->xnmbar(k - 1, i, j, state_->itp));
        const double upper =
            LamdaFactor(bmod2, state_->xnmbar(k, i, j, state_->itp));
        const double lam1 = std::sqrt(state_->ped(k - 1, i, j) *
                                      state_->ped(k, i, j) * lower * upper);
        const double lam2 = std::sqrt(state_->hall(k - 1, i, j) *
                                      state_->hall(k, i, j) * lower * upper);
        const double rel = 1.0e-12;
        EXPECT_NEAR(state_->lam1(k, i, j), lam1, rel * std::abs(lam1) + 1e-300)
            << "lam1 @k=" << k << " i=" << i << " j=" << j;
        EXPECT_NEAR(state_->lxx(k, i, j), lam1 * rot_xx,
                    rel * std::abs(lam1 * rot_xx) + 1e-300)
            << "lxx @k=" << k;
        EXPECT_NEAR(state_->lyy(k, i, j), lam1 * rot_yy,
                    rel * std::abs(lam1 * rot_yy) + 1e-300)
            << "lyy @k=" << k;
        EXPECT_NEAR(state_->lyx(k, i, j), lam2 * sin_dip + lam1 * rot_xy,
                    rel * std::abs(lam2 * sin_dip + lam1 * rot_xy) + 1e-300)
            << "lyx @k=" << k;
        EXPECT_NEAR(state_->lxy(k, i, j), lam2 * sin_dip - lam1 * rot_xy,
                    rel * std::abs(lam2 * sin_dip - lam1 * rot_xy) + 1e-300)
            << "lxy @k=" << k;
      }
    }
  }
}

// 输入取 time_level，Fortran 传的是 itp：改 itc 不该动结果，改读 itc 就该动。
TEST_F(IonDragTest, ReadsTheGivenTimeLevel) {
  const int itp = state_->itp;
  const int itc = state_->itc;
  Run(itp);
  std::vector<double> before;
  for (int j = kLat0; j <= kLat1; ++j) {
    for (int i = kLon0; i <= kLon1; ++i) {
      for (int k = 1; k <= grid_.Nlevp1(); ++k) {
        before.push_back(state_->lxx(k, i, j));
      }
    }
  }

  // itc 的电离成分翻三倍，itp 不动。
  for (int j = kLat0; j <= kLat1; ++j) {
    for (int i = kLon0; i <= kLon1; ++i) {
      for (int k = 1; k <= grid_.Nlevp1(); ++k) {
        (*state_).te(k, i, j, itc) *= 3.0;
        (*state_).o2p(k, i, j, itc) *= 3.0;
      }
    }
  }
  Run(itp);
  std::size_t n = 0;
  for (int j = kLat0; j <= kLat1; ++j) {
    for (int i = kLon0; i <= kLon1; ++i) {
      for (int k = 1; k <= grid_.Nlevp1(); ++k) {
        EXPECT_DOUBLE_EQ(state_->lxx(k, i, j), before[n++])
            << "改 itc 却动了 itp 的结果 @k=" << k;
      }
    }
  }

  Run(itc);
  bool changed = false;
  n = 0;
  for (int j = kLat0; j <= kLat1; ++j) {
    for (int i = kLon0; i <= kLon1; ++i) {
      for (int k = 1; k <= grid_.Nlevp1(); ++k) {
        changed = changed || state_->lxx(k, i, j) != before[n++];
      }
    }
  }
  EXPECT_TRUE(changed) << "换到 itc 结果一点没变，说明时间层级没读对";
}

// 次要离子确实进了输入（lamdas.F:262-268 的 ne=op+o2p+nplus+n2p+nop，加上
// sigma_ped 里它们自己的那一项）。elden 接上之前 State 里它们是 0，这条把
// 「0 是没接线，不是不需要」钉住，所以三种离子各单独加一遍。
TEST_F(IonDragTest, MinorIonDensitiesEnterTheDrag) {
  const int nlev = grid_.Nlevp1();
  auto ped_sum = [this, nlev] {
    double total = 0.0;
    for (int j = kLat0; j <= kLat1; ++j) {
      for (int i = kLon0; i <= kLon1; ++i) {
        for (int k = 1; k < nlev; ++k) {
          total += state_->ped(k, i, j);
        }
      }
    }
    return total;
  };
  auto set_minors = [this, nlev](tiegcm::Field<3> tiegcm::State::* member) {
    for (int j = kLat0; j <= kLat1; ++j) {
      for (int i = kLon0; i <= kLon1; ++i) {
        for (int k = 1; k <= nlev; ++k) {
          (*state_).nplus(k, i, j) = 0.0;
          (*state_).n2p(k, i, j) = 0.0;
          (*state_).nop(k, i, j) = 0.0;
          if (member != nullptr) {
            ((*state_).*member)(k, i, j) = 1.0e4;
          }
        }
      }
    }
  };

  using Member = tiegcm::Field<3> tiegcm::State::*;
  set_minors(nullptr);
  Run(state_->itp);
  const double none = ped_sum();
  ASSERT_GT(none, 0.0) << "没有次要离子时电导率就是 0，输入没接上";

  for (const auto& [name, member] : std::vector<std::pair<const char*, Member>>{
           {"N+", &tiegcm::State::nplus},
           {"N2+", &tiegcm::State::n2p},
           {"NO+", &tiegcm::State::nop}}) {
    set_minors(member);
    Run(state_->itp);
    EXPECT_GT(ped_sum(), none) << name << " 没有进 lamdas 的输入";
  }
}

// colfac 现在是 ConductivityInput 里唯一由调用方给的标量。Fortran 从
// input_module 取它（lamdas.F:21），而 conductivity.h 里那份 1.5 只是默认值，
// 所以这一条钉住「传进去的数确实进了结果」：否则参数会被静默忽略，而
// oplus（oplus.F:371 用同一个键）接上之后两条路径会各用各的值。
TEST_F(IonDragTest, CollisionFactorReachesTheDrag) {
  auto sums = [this] {
    double drag = 0.0;
    double ped = 0.0;
    for (int j = kLat0; j <= kLat1; ++j) {
      for (int i = kLon0; i <= kLon1; ++i) {
        for (int k = 1; k <= grid_.Nlevp1(); ++k) {
          drag += std::abs(state_->lxx(k, i, j));
        }
        for (int k = 1; k < grid_.Nlevp1(); ++k) {
          ped += state_->ped(k, i, j);
        }
      }
    }
    return std::pair(drag, ped);
  };

  Run(state_->itp, 1.5);
  const auto base = sums();
  Run(state_->itp, 4.5);
  const auto tripled = sums();

  // vni（O+ 与中性成分的碰撞频率）随 colfac 单调增，拖曳 ∝ vni 因此上升。
  // 电导率那一侧不声明方向：lamdas.F 的 sigma_ped 有 ν/(ν²+Ω²) 的形状，对 ν
  // 并不单调，符号随 regime 变（本合成大气上实测是升的）。这里只要它「动了」，
  // 不动就说明参数被调用方忽略、内核继续用 conductivity.h 的默认值。
  EXPECT_GT(tripled.first, base.first) << "colfac 没进 O+ 的碰撞频率";
  EXPECT_GT(std::abs(tripled.second - base.second), 0.01 * base.second)
      << "colfac 没进电导率";
}

// oplus 有三处除 bz 的裸分母（oplus.F:477 除 djbz=dj*bz、478-479 再除一次 bz、
// 586 除 ubca=bz^2*...），Fortran 全程没有保护，它的安全性完全取决于「网格点
// 没有正好落在磁赤道上」。bz 是单位磁向量的垂直分量，即 |sin(磁倾角)|，所以
// 这一条给 oplus 的移植立一个可以依赖的前提：2.5° 网格上 min|bz| 明显大于 0。
//
// 实测（2026-10-15，IGRF-14、2002 年第 81 天）：min|bz| = 8.7156e-2，落在派生量
// 的下标 (i=39, j=31)，也就是模型经度 41（glon=-80 度）与纬度 -13.75 度——南美
// 上空的磁赤道附近，最小磁倾角约 5 度。界取 5e-2（实测的 0.57 倍）：足够抓住
// 磁量映射或世代出错导致的「网格点压到磁赤道上」，又不至于被一次正常的
// IGRF 世代更新误伤。
TEST(MagFieldDerivedOnModelGrid, VerticalComponentStaysAwayFromZero) {
  auto grid = LoadOneDayGrid();
  if (!grid) {
    GTEST_SKIP() << "缺一天算例配置：" << grid.error();
  }
  const auto& magnetic = CachedMagField(*grid, 2002.0 + 81.0 / 366.0);
  if (!magnetic) {
    GTEST_SKIP() << "磁几何装配失败：" << magnetic.error();
  }
  const tiegcm::MagFieldDerived& m = *magnetic;
  ASSERT_EQ(m.nlon, 144);
  ASSERT_EQ(m.nlat, 72);

  double min_abs = 0.0;
  int min_i = 0, min_j = 0, zero_count = 0;
  bool first = true;
  for (int j = 1; j <= m.nlat; ++j) {
    for (int i = 1; i <= m.nlon; ++i) {
      const double v = std::abs(m.bz[m.Idx(i, j)]);
      if (v == 0.0) {
        ++zero_count;
      }
      if (first || v < min_abs) {
        first = false;
        min_abs = v;
        min_i = i;
        min_j = j;
      }
    }
  }
  EXPECT_EQ(zero_count, 0) << "有网格点正好落在磁赤道上，oplus 的除法会炸";
  EXPECT_GT(min_abs, 5.0e-2)
      << "实测 " << min_abs << " 在 (i=" << min_i << ", j=" << min_j << ")";
}

}  // namespace
