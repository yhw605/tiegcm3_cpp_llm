// Per-latitude orchestration of ComputeIonDrag (lamdas wiring, dynamics.F:418-441).
// The lamdas kernel itself is tested by test_conductivity; this file verifies only
// the wiring: model-longitude to magnetic-column mapping, writeback index bounds,
// full/half-level conventions, time levels, and that minor ions enter the inputs.
// Pointwise comparison against Fortran is in test_fortran_reference.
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

// Pre-fill unrequested cells with this sentinel: lamdas cannot produce it
// (conductivities and drag coefficients are ~1e-20..1e7), so any cell still
// holding the sentinel afterward was never written.
constexpr double kSentinel = 1.0e99;

// Avogadro's constant from lamdas.F.
constexpr double kAvo = 6.023e23;

constexpr int kLon0 = 5;
constexpr int kLon1 = 12;
constexpr int kLat0 = 30;
constexpr int kLat1 = 36;

// Scaling factor from half-level conductivity to lamdaNtmp (lamdas.F:302-309):
// lamdaNtmp = sigma*(1e-4*B)^2*Avo/(1e3*xnmbar).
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

  // Synthetic atmosphere varying in both k and i so any miswired k or i writeback
  // shows up. Populates both time levels with distinct values (for the time-level test).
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
          // n2, minor ions, and electric field have no time dimension.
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

  // Dip-angle clamping and rotation factors from lamdas.F:143-152, computed independently from MagFieldDerived.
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

// magdyn stores interior columns at model longitude i+2, with two periodic columns
// on each end. The independent reference wraps longitude modulo nlon, without relying on Fortran index formulas.
TEST(IonDragMapping, ModelLongitudeWrapsLikeTheGeographicGrid) {
  const int nlon = 144;
  for (int i = 1; i <= nlon + 4; ++i) {
    const int wrapped = ((i - 3) % nlon + nlon) % nlon + 1;
    EXPECT_EQ(tiegcm::InteriorLon(i, nlon), wrapped) << "模型经度 " << i;
  }
}

// Writes only the requested (k,i,j) box: +-2 halos are untouched byte-for-byte, conductivities stop at half-levels, drag coefficients cover all full levels.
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
    // +-2 longitude and latitude halos: lamdas loops only over lon0:lon1, lat0:lat1.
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
        // Conductivities are defined on half-levels: Fortran's sigma_ped is computed only up to lev1-1.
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

// Full-level quantities are interpolated from half-level conductivities (lamdas.F:320-337),
// and the four rotated coefficients are combined from lamda1/lamda2. Here we recompute them
// directly from State's written ped/hall and the magnetic field, exposing any k/i or rotation-factor mismatch.
TEST_F(IonDragTest, FullLevelsComeFromTheHalfLevelConductivities) {
  const int nlev = grid_.Nlevp1();
  Run(state_->itp);
  // Top-level conductivity is not written, so the interpolation check covers half-level pairs k=2..nlev-1.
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

// Inputs are read from time_level (Fortran passes itp): modifying itc must not affect results, and reading itc must change them.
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

  // Triple ionized species in itc while leaving itp untouched.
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

// Minor ions actually enter the inputs (ne=op+o2p+nplus+n2p+nop in lamdas.F:262-268,
// plus their own terms in sigma_ped). Before elden is wired up they are 0 in State; this
// pins down that 0 meant unwired rather than unneeded by adding each of the three ions separately.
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

// colfac is currently the only caller-supplied scalar in ConductivityInput. Fortran
// reads it from input_module (lamdas.F:21), whereas 1.5 in conductivity.h is only a
// default; this test pins down that the passed value actually reaches the result rather
// than being silently ignored (which would desync from oplus at oplus.F:371).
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

  // vni (O+-neutral collision frequency) increases monotonically with colfac, and drag
  // is proportional to vni so it rises. No sign is asserted for conductivity: sigma_ped
  // in lamdas.F has the form nu/(nu^2+Omega^2), which is non-monotonic in nu and flips
  // sign by regime (on this synthetic atmosphere it increases). We only require it to
  // move; staying unchanged would mean the caller argument was ignored in favor of the default.
  EXPECT_GT(tripled.first, base.first) << "colfac 没进 O+ 的碰撞频率";
  EXPECT_GT(std::abs(tripled.second - base.second), 0.01 * base.second)
      << "colfac 没进电导率";
}

// oplus has three unguarded divisions by bz (oplus.F:477 divides by djbz=dj*bz,
// 478-479 divides by bz again, and 586 divides by ubca=bz^2*...). Fortran has no
// guard at all; its safety relies entirely on grid points never landing exactly on
// the magnetic equator. bz is the vertical component of the unit magnetic vector,
// i.e. |sin(dip)|, so this test establishes a prerequisite for porting oplus:
// min|bz| on the 2.5-deg grid stays well above 0.
//
// Measured (2026-10-15, IGRF-14, 2002 day 81): min|bz| = 8.7156e-2 at derived
// index (i=39, j=31), i.e., model lon 41 (glon=-80 deg) and lat -13.75 deg — near
// the magnetic equator over South America (min dip ~5 deg). Threshold 5e-2 (~0.57x
// measured) catches mapping/epoch bugs that push a grid point onto the magnetic
// equator without being tripped by a normal IGRF epoch update.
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
