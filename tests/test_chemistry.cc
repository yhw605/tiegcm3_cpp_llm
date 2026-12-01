// Unit tests for qinite, elden, qjoule/qjion, and comp_n2d (WP3-3 / WP3-4b / WP4-1).
// Pointwise kernel comparisons against Fortran live in test_fortran_reference;
// this file covers behaviors that reference comparison cannot catch:
// accumulation vs. overwrite, branching ratios and constant table positions,
// lower-boundary matrices, transport of quartic root results, and write-back
// index ranges and time levels.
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

// Unphysical sentinel value used to mark "must not be written here".
constexpr double kSentinel = 1.0e99;

constexpr int kLon0 = 5;
constexpr int kLon1 = 9;
constexpr int kLat0 = 20;
constexpr int kLat1 = 22;

// Three-band weights from qinite.F:53 and cross-section tables from qinite.F:60-66,
// restated independently for testing: first index is band, second is species (o2, o, n2).
// The column sums of al*si for the three species are the three sums below, used by tests
// as analytic coefficients.
constexpr double kAl[3] = {1.5e7, 1.5e6, 1.5e6};
constexpr double kSiO2[3] = {1.0e-18, 22.0e-18, 16.0e-18};
constexpr double kSiO1[3] = {0.0, 10.24e-18, 8.40e-18};
constexpr double kSiN2[3] = {0.0, 23.11e-18, 11.61e-18};

[[nodiscard]] double BandSum(const double table[3]) {
  return kAl[0] * table[0] + kAl[1] * table[1] + kAl[2] * table[2];
}

// alfa from lbc.F:542 and pshelb from lbc.F:36.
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

  // Populate fields read by qinite pointwise. mmr uses a profile linear in k so
  // any k-indexing bug is exposed; the two time levels are filled with distinct values.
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
// SpeciesBoundaryMatrix (bndcmp in lbc.F:525-593)
// ---------------------------------------------------------------------------

// b and fb are defined by b=(e/dz-f/2)^-1 (e/dz+f/2) and fb=(e/dz-f/2)^-1 g.
// Only e(2,2)=1 is nonzero, f=[[1,1,0],[0,-1,0],[0,0,1]], g=-(alfa,0,pshelb).
// Letting h=1/dz and r=(h-0.5)/(h+0.5), the three matrix rows simplify to closed form:
//   row 1: (-1, -1-r, 0)   row 2: (0, r, 0)   row 3: (0, 0, -1)
//   fb = (2*alfa, 0, 2*pshelb)
// The He row is he(-1/2) = -he(1/2) + 2*pshelb, independent of dz -- a mirror boundary.
// Checking against closed form rather than repeating the same matrix multiply catches
// transposed/inverted Inverse3 or misplaced e/f/g entries.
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
  // The O row has only the diagonal entry with 0 < r < 1 (for h > 0), pinning the sign of f(2,2)=-1.
  EXPECT_GT(r, 0.0);
  EXPECT_LT(r, 1.0);
  EXPECT_DOUBLE_EQ(b.fb[1], 0.0);
}

// ---------------------------------------------------------------------------
// Qinite (qinite.F)
// ---------------------------------------------------------------------------

// Lower boundary acts only on the k=lev0 interface level. Taking o2=o1=he=0 (so all
// interface averages of o2i are 0), only the fb term leaks in from below:
// o2i(1)=0.5*fb(1)=alfa, and all levels above are 0. This pins that the lower
// boundary applies only to one level and uses b*psi+fb.
TEST_F(ChemistryTest, QiniteBottomBoundaryUsesTheLbcMatrix) {
  const int nlev = grid_.Nlevp1();
  // Give xnmbari a physical magnitude (1e13) so increments are ~1 instead of 1e-13:
  // strict equality-to-zero assertions below would otherwise be swallowed by rounding.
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

  // Only the xnmbari(1)=1e13 level is nonzero: 0.67*(sum al*si_o2)*o2i(1)/32, with o2i(1)=alfa.
  const double scale = BandSum(kSiO2) / 32.0;
  const double want = 0.67 * kAlfa * scale * 1.0e13;
  EXPECT_NEAR(work_->qo2p(1, kLon0, lat), want, 1.0e-12 * want)
      << "底界面的背景电离率不对";
  for (int k = 2; k <= nlev; ++k) {
    EXPECT_DOUBLE_EQ(work_->qo2p(k, kLon0, lat), 0.0)
        << "k=" << k << " 的界面混合比不该从全零的成分里得到非零值";
  }
  // The O interface mixing ratio at the bottom interface is 0.5*(b(2,1)*o2 + (b(2,2)+1)*o1 + fb(2));
  // with all three species zero and fb(2)=0, qop is zero for k>=2, leaving only the
  // 0.33/0.67 O2 branch contribution at k=1.
  for (int k = 2; k <= nlev; ++k) {
    EXPECT_DOUBLE_EQ(work_->qop(k, kLon0, lat), 0.0);
  }
  EXPECT_NEAR(work_->qop(1, kLon0, lat), (0.33 / 0.67) * want, 1.0e-12 * want)
      << "qop 的底界面增量与 qo2p 的分支比不对";
}

// Branching ratios and band weights: 0.67/0.33, 0.86/0.14, and 1.57 are three independent
// ratio fingerprints verifiable without knowing any absolute coefficients, catching any
// mis-transcribed sa/si/al table.
TEST_F(ChemistryTest, QiniteBranchRatiosAndAccumulation) {
  const int nlev = grid_.Nlevp1();
  // Set o1=0 so qop receives only the O2 branch and the ratio is purely 0.33/0.67.
  // Use physical magnitude for xnmbari: qinite increments are ~1e-13, which would be
  // swallowed by floating-point rounding against a baseline of 1.0, turning ratios into noise.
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
          *q = 1.0;  // Accumulate rather than overwrite: shift baseline uniformly to 1
        }
      }
    }
  }
  const int lat = kLat0;
  tiegcm::Qinite(*constants_, *state_, state_->itp, 1, nlev, kLon0, kLon1, lat,
                 work_.get());

  // Analytic relations between increments, all at k=2 (interface free of fb).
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

  // Absolute magnitude. The interface indexing convention follows Fortran
  // o2i(k+1)=0.5*(o2(k)+o2(k+1)), so full level k uses the average of k-1 and k,
  // while xnmbari is at full level k itself. For linear profiles at k=2:
  // o2i=0.2*(1+0.01*0.5) and xnmbari=1e13*(1+0.01*1).
  const double o2i = 0.2 * (1.0 + 0.01 * 0.5);
  const double xnmbari = 1.0e13 * (1.0 + 0.01 * 1.0);
  const double want = 0.67 * BandSum(kSiO2) * o2i / 32.0 * xnmbari;
  EXPECT_NEAR(dq_o2, want, 1.0e-12 * want)
      << "背景电离率的绝对幅度（波段权重、rmassinv 或界面下标不对）";

  // Raise o1 to verify the O background term uses 1/16 separately: the sa/si tables in
  // qinite.F differ only in the first row (o2), so swapping si for sa would show up here.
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
  // With beta9n and no both zero, qnop must remain untouched across both calls.
  for (int k = 1; k <= nlev; ++k) {
    EXPECT_DOUBLE_EQ(work_->qnop(k, kLon0, lat), 1.0)
        << "k=" << k << " 的 qnop 被无中生有了";
  }
}

// On the night side (huge optical depth), background ionization vanishes and only NO
// ionization remains; this also pins exp(-tau) placement and both branches of qnop
// (bottom level uses no(1) directly; levels above average adjacent levels).
TEST_F(ChemistryTest, QiniteNightSideLeavesOnlyNoIonization) {
  const int nlev = grid_.Nlevp1();
  FillComposition(0.2, 0.05, 0.01, 0.74, 3.0e-7, 2.0);
  const double beta9n = 5.0e9 * 2.0e-18;
  for (int j = kLat0 - 2; j <= kLat1 + 2; ++j) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      for (int k = 1; k <= nlev; ++k) {
        work_->vo2(k, i, j) = 1.0e30;  // sa*vo >> 1 -> exp(-tau)=0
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
  // Bottom level: beta9n*no(1)*xnmbari(1)/30.
  const double want_bottom =
      beta9n * 3.0e-7 * 2.0 / 30.0;  // step is 1 for both no(1) and xnmbari(1)
  EXPECT_NEAR(work_->qnop(1, kLon0, lat), want_bottom, 1.0e-12 * want_bottom)
      << "qnop 底层用的该是 no(1) 本身";
  // k=2: uses (no(2)+no(1))/2 and xnmbari(2).
  const double want_second =
      beta9n * 0.5 * (3.0e-7 * 1.01 + 3.0e-7) * 2.0 * 1.01 / 30.0;
  EXPECT_NEAR(work_->qnop(2, kLon0, lat), want_second, 1.0e-12 * want_second)
      << "qnop 往上第二层起该用相邻两层平均";
  EXPECT_GT(work_->qnop(1, kLon0, lat), 0.0);
}

// Write only the requested box: halo columns and other latitudes must remain untouched.
// Cannot use a large sentinel here because qinite accumulates: 1e99 plus a physical
// increment is still 1e99, masking writes. Use 0 as unwritten marker and require > 0 inside.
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

// Time level: qinite reads the itp passed from dynamics.F (all six arguments at
// dynamics.F:248-256 are itp), not itc. Each sub-case scales a single field between
// the two time levels while zeroing others so the ratio is analytically known, catching
// any hardcoded time level or miswired field level.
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
  // Fill the whole domain with a profile linear in k, differing by factor between time levels.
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

  // 1) Only o2 differs by 2x at itc: both qo2p and qop scale by exactly 2x.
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

  // 2) Only o1 differs by 4x while o2 is identical across levels: qo2p ratio must be 1
  //    (independent of o1), and only the qbo1 part of qop changes.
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
  // qop = (0.33*qbo2 + qbo1)*xnmbari with qbo1 proportional to o1, so
  // ratio = (0.33*qbo2 + 4*qbo1)/(0.33*qbo2 + qbo1); solve for qbo1 from the two measurements.
  const double band_o2 = o2p_ref / 0.67;  // = qbo2*xnmbari
  const double qbo1 = op_ref - 0.33 * band_o2;
  ASSERT_GT(qbo1, 0.0);
  const double want = (0.33 * band_o2 + 4.0 * qbo1);
  EXPECT_NEAR(qop(3), want, 1.0e-12 * want)
      << "o1 的界面读值没跟着 time_level 走";

  // 3) Only xnmbari differs by 3x: both rates scale by 3x.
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

  // 4) Night side (huge vo*) leaves only NO ionization: no differs by 5x, so qnop scales by 5x.
  //    Reset xnmbari factor=1 so its own multiplier does not enter the qnop ratio.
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
  // reset zeroed vo* as well, so raise them again here.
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
// EldenColumn (elden.F)
// ---------------------------------------------------------------------------

namespace {

// Flat input for one latitude band with conservative nonzero defaults; tests override individual fields.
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

// With zero production (ionization rates, N4S, NO, xiop2* all zero), the quartic reduces to
// a4*x^4=0 with root 0, clamped to 1 at elden.F:201 and raised to 100 by nelimit; all three
// molecular ions and O2+ are 0. Analytic zero-source limit independent of solver details.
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

// Electron density is the geometric mean of adjacent roots, with boundary extrapolation using
// three roots (elden.F:226-240). This test does not check the roots themselves (handled by
// vquart in test_numerics), only root-to-electron mapping using the returned root. The profile
// must vary with k: in a uniform column adjacent roots are nearly equal, making geometric and
// arithmetic means indistinguishable within 1e-10 and failing to catch mutations.
// Vary op_upd rather than q*: at FlatInput magnitudes the roots are dominated by a3x^3+a4x^4
// with fg=op_upd+N+ (root scales ~sqrt(op_upd): 1.42x per level gives 1.19x), whereas scaling
// the three q* by 1.42 moves the root by only 7.5e-6 (governed by a non-quartic branch).
TEST_F(ChemistryTest, EldenElectronsAreRootGeometry) {
  ElectronDensityInput in = FlatInput(8, 2);
  for (int k = 0; k < in.nlev; ++k) {
    for (int i = 0; i < in.nlon; ++i) {
      const double decay = std::exp(0.35 * k);  // Exponential variation with height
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
    // No root at the top level: Fortran only loops k=lev0:lev1-1.
    EXPECT_DOUBLE_EQ(out.root[in.Idx(top, i)], 0.0);
  }
}

// Closed form for N+ (elden.F:89-91). Recomputes Fortran directly to pin three error-prone
// details: qnp uses the average of k and k+1, N2D reciprocal mass is 1/14 rather than 1/28
// (per cons.F:63-64), and O number density has a 1e6 floor (Wu 2024-01).
TEST_F(ChemistryTest, EldenNitrogenIonMatchesClosedForm) {
  ElectronDensityInput in = FlatInput(6, 3);
  // Vary qnp linearly with k so k vs k+-1 misindexing is exposed. Suppress o2 and o1 so
  // (rk6+rk7)*N(O2) in the denominator drops to ~1e-10, making rk8*N(O) with the 1e6 floor
  // (Wu 2024-01) dominate the denominator and exposing whether the floor is active.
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
  // Evidence that the floor is active: without the 1e6 floor on o1_cm3, denominator is much smaller and nplus much larger.
  const std::size_t here = in.Idx(0, 0);
  const double without_floor =
      (0.5 * (in.qnp[here] + in.qnp[here + in.nlon]) +
       tiegcm::kRk10 * in.op[here] * in.n2d[here] * in.xnmbar[here] / 14.0) /
      ((tiegcm::kRk6 + tiegcm::kRk7) * in.o2[here] / 32.0 * in.xnmbar[here] +
       tiegcm::kRk8 * in.o1[here] / 16.0 * in.xnmbar[here]);
  EXPECT_GT(without_floor, 10.0 * out.nplus[here])
      << "o1_cm3 的 1e6 下限没有生效";
}

// Illuminate each source of N2+ and O2+ separately to confirm it enters the equations.
// The baseline disables qn2p/qo2p/qnp/op/op_upd/n2d/xiop2p/xiop2d, keeping only qnop/beta9*NO/N4S:
// first so the quartic still has a0=-e*c*(a+b+d)<0 (zeroing all sources degenerates to x^2(...)=0,
// which vquart is not guaranteed to solve), and second so baseline N2+ and O2+ are exactly 0.
// The other three cases enable one channel each: N2+ takes xiop2p/xiop2d/qn2p, O2+ takes op_upd
// and xiop2d, while N+ takes none (fed only by qnp and op*N2D).
// Note: an ordering check (o2p fed only d < both b and d < b directly) does not cleanly separate
// channels: kRk23/kRk16 in d already differ by 1.667x (measured n2p ratio 13.53/22.55 = 8.0/4.8),
// so deleting kRk26*xiop2d from b would still satisfy the ordering (1.667>1). That term is covered
// by single-step reference comparison (wrong coefficient pushes seeded ELDEN/O2P row past 1.5e-7).
// Similarly n2p=d/(e+ra3*Ne) shifts both numerator and denominator, slightly decreasing when source
// increases (0.00106499->0.00106429), so N+ uses equality assertions and N2+ uses nonzero checks.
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
  const int n = 6 * 2 - 2;  // Number of compared (k,i) points: k<nlev-1

  const ElectronDensityResult plain =
      tiegcm::EldenColumn(*constants_, baseline());
  for (int at = 0; at < n; ++at) {
    EXPECT_DOUBLE_EQ(plain.n2p[at], 0.0) << "没有源就不该有 N2+";
    EXPECT_DOUBLE_EQ(plain.o2p[at], 0.0) << "没有源就不该有 O2+";
    EXPECT_GT(plain.nop[at], 0.0)
        << "NO+ 的源（qnop 与 beta9·NO）还在，不该是 0";
  }

  // 1) xiop2p only: feeds only d of N2+.
  ElectronDensityInput only_p = baseline();
  set(&only_p.xiop2p, 1.0e3);
  const ElectronDensityResult out_p = tiegcm::EldenColumn(*constants_, only_p);
  // 2) xiop2d only: feeds both d and b.
  ElectronDensityInput only_d = baseline();
  set(&only_d.xiop2d, 1.0e3);
  const ElectronDensityResult out_d = tiegcm::EldenColumn(*constants_, only_d);
  // 3) op_upd only: feeds only b (and a).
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
    // xiop2p does not enter b, but its d converts to O2+ via h*d/(e+ra3*Ne) (N2+ + O2 -> O2+ + N2),
    // so nonzero o2p is expected. Magnitude separates the three paths (measured at k=2:
    // 1.6e-4 / 4.0e-4 / 5.7e4): d-only is smallest, b+d middle, and direct b three orders larger.
    EXPECT_GT(out_p.o2p[at], 0.0);
    EXPECT_LT(out_p.o2p[at], out_d.o2p[at]) << "at=" << at;
    EXPECT_LT(out_d.o2p[at], out_op.o2p[at]) << "at=" << at;
    EXPECT_DOUBLE_EQ(out_p.nplus[at], plain.nplus[at]);
    EXPECT_DOUBLE_EQ(out_d.nplus[at], plain.nplus[at]);
    EXPECT_DOUBLE_EQ(out_op.nplus[at], plain.nplus[at]);
    // Electron density must be checked via raw root: at this scale root is ~45, clamped to 100
    // by nelimit (both plain and only_p electrons are 100). Raising the source moves the raw
    // quartic root (44.9467->44.9469), which is masked after clamping.
    EXPECT_GT(out_p.root[at], plain.root[at]) << "xiop2p 没进四次方程";
    EXPECT_GT(out_d.root[at], plain.root[at]) << "xiop2d 没进四次方程";
    EXPECT_GT(out_op.root[at], plain.root[at]) << "op_upd 没进四次方程";
    EXPECT_GE(out_p.electrons[at], plain.electrons[at]);
    EXPECT_GT(out_op.electrons[at], plain.electrons[at]);
  }
}

// Pin the xiop2d term entering b (`rk26*xiop2d*o2*rmassinv_o2` at elden.F:107) separately.
// The test above cannot isolate it: xiop2d enters both b and d, and kRk23 in d is already
// 1.667x larger than kRk16, mixing the two in the ordering "xiop2d gives more O2+ than xiop2p";
// single-step reference logs miss it too (changing rmassinv_o2 to rmassinv_n2, a 32/28=1.14x
// factor, keeps seeded O2P under 1.5e-7 since step-1 O2+ is dominated by rk1*op_upd*O2).
// The knob is n2=0: d carries an n2 factor (elden.F:118), so d=0, n2p=0, and h*d/(e+ra3*Ne)=0,
// leaving b as the sole O2+ path with closed form:
//   o2p = kRk26*xiop2d*o2/32 / (c + ra2*Ne), c = xnmbar*rk4*n4s/14
// (no must also be 0 to avoid adding rk5*no/30 to c; n4s must stay nonzero so c!=0 and
// a0=-e*c*(a+b+d)!=0, avoiding quartic degeneration). Uses returned root for Ne without re-solving.
TEST_F(ChemistryTest, EldenXiop2dEntersBWhenNitrogenIsZero) {
  ElectronDensityInput in = FlatInput(6, 3);
  for (std::vector<double>* v : {&in.n2, &in.no, &in.qo2p, &in.qn2p, &in.qnp,
                                 &in.qnop, &in.op, &in.op_upd, &in.n2d}) {
    std::fill(v->begin(), v->end(), 0.0);
  }
  for (int k = 0; k < in.nlev; ++k) {
    for (int i = 0; i < in.nlon; ++i) {
      // Vary o2 with (k,i): b is proportional to it, catching wrong denominator or dropped o2.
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
      // nop takes the other path: with a=0 and d=0, nop = c*o2p/(ra1*Ne).
      const double want_nop =
          c * out.o2p[here] / (in.ra1[here] * out.root[here]);
      EXPECT_NEAR(out.nop[here], want_nop, 1.0e-10 * want_nop)
          << "k=" << k << " 的 NO+ 与只由 o2p 供的闭式不符";
    }
  }
}

// Charge neutrality (WP3 acceptance item from doc 20 §7). The quartic itself expresses neutrality:
//   Ne = op_upd + nplus + n2p(Ne) + o2p(Ne) + nop(Ne)
// nplus is an algebraic expression computed before solving, while the other three are algebraic
// functions of Ne that expand into a4*Ne^4+...+a0=0. Thus the residual (four ions + O+ - root)
// equals the vquart root residual, independent of chemical rate magnitudes -- an independent
// end-to-end check of coefficient assembly, root-finding, and ion algebra rather than a Fortran
// replay. Use root rather than electrons: electrons are geometric means of adjacent roots and
// differ from full-level values by a second-order term.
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
// SolveElectronDensity wiring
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
        // ra1/ra2/ra3 cannot all be zero: leading quartic coefficient a4=ra1*ra2*ra3
        // (elden.F:161) is the divisor in the final vquart step (elden.F:323-325), so zeroing
        // them causes division by zero. These three recombination rates are never zero in Fortran.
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
  // elden reads xnmbar from state rather than work; the loop above only zeroes chemical rates.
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
        // itc is written; itp must remain byte-for-byte untouched.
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
          // Top level: Fortran loop k=lev0:lev1-1 does not touch minor ions.
          EXPECT_EQ(state_->nplus(k, i, j), kSentinel)
              << "elden 不该写顶层的次要离子";
          EXPECT_EQ(state_->n2p(k, i, j), kSentinel);
          EXPECT_EQ(state_->nop(k, i, j), kSentinel);
        }
      }
    }
  }
  // Zero-source columns must not invent electrons: nelimit=100 is the only floor here.
  EXPECT_GE(state_->ne(3, kLon0, kLat0, state_->itc), 100.0);
}

// ---------------------------------------------------------------------------
// Solar zenith angle chi retained by Chapman (chapman.F:69-76)
// ---------------------------------------------------------------------------

// chi used to be discarded after computation, and is now retained in work->chi because
// opflux in oplus (oplus.F:287-295) switches day/night at 80/100 deg. Three checks pin one
// defect each: closed form at local noon (wrong formula), nonzero along the whole longitude
// (only one column or none written), and zero at unrequested latitudes (overran Surface).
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
  constexpr int kDay = 172;  // Near summer solstice, ensuring both day and night at this latitude
  // Pick a UT placing kLon0 at local noon: slt = seconds/3600 + glon/15 (mod 24).
  // kLon0 is in 3..nlon+2 and ModelLongitude uses glon(i-2) (glon0 at chapman.F:60-62),
  // so use the same mapping rather than duplicating the periodic branch.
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
    // chi lies in (0, pi), so the Surface zero-initialization is a reliable unwritten sentinel.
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
// qjoule_ti (qjoule.F:9-90): ion Joule heating fed into settei
// ---------------------------------------------------------------------------

// Hand-crafted column where every term in qjoule.F evaluates to hand-computable numbers.
// All five ions set to 1 give half-level mean ion molar mass m_i=(16+32+14+28+30)/5=24;
// neutral mbar=24 gives mfac=m_n/(m_i+m_n)=0.5. Constant lam1=1e-4 gives interface mean 1e-4.
// ExB ion velocity ui/vi/wi=0 (true value for E=0), neutral wind un=100, vn=50; omega=1e-6
// and scht=1e6 give vertical neutral wind vert_vel=0.5*(1e-6+1e-6)*1e6=1.0. Thus:
//   du=-100, dv=-50, dw=-1 -> du^2+dv^2+dw^2=12501
//   qji_ti = mfac * 0.5*(lam1+lam1) * 12501 = 0.5*1e-4*12501 = 0.62505
// Checking closed form rather than repeating the multiply-add exposes any error in m_i weights
// (rmass coefficients at qjoule.F:63-67), mfac ratio, scht*omega for vert_vel, or 0.5*(k+k+1)
// interface-to-half-level averaging. Top level lev1 is not written (comment at qjoule.F:87).
TEST_F(ChemistryTest, JouleHeatingIonHandColumnMatchesClosedForm) {
  const int nlev = grid_.Nlevp1();
  const int t = state_->itp;
  // Seed output with sentinel first to verify top level is not written.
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
// qjoule_tn (qjoule.F:92-185): neutral temperature Joule heating, writes work->qji_tn
// ---------------------------------------------------------------------------

// Closed form for hand-crafted column matching the Field<3> version (NeutralJoule in test_temperature):
// ui/vi/wi=0, un=100, vn=50, omega=1e-6, scht=1e6 give:
//   vel_zonal=-100  vel_merid=-50  vel_vert=0.5*(0-1e6*(1e-6+1e-6))=-1
//   qji_tn = 0.5*(1e-4+1e-4)*(100^2+50^2+1^2)*1.5 = 1e-4*12501*1.5 = 1.87515
// Verifies the production entry reads State at the passed time_level: poisoning omega and scht
// at the other time level must leave output bit-identical -- Fortran passes itp at dynamics.F:815,
// whereas dt/duv use itc written earlier in the step by swdot; reading the wrong level silently
// uses the wrong vertical velocity without crashing.
TEST_F(ChemistryTest, JouleHeatingNeutralHandColumnMatchesClosedForm) {
  const int nlev = grid_.Nlevp1();
  const int t = state_->itp;
  const int other = state_->itc;
  // Seed output with sentinel to verify top level is unwritten and only lon0:lon1 and the passed lat are written.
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
        // Fill the other time level with distinct values so reading the wrong level is caught immediately.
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
  // One cell outside bounds must remain sentinel: other latitudes and halos must not be touched.
  for (int k = 1; k <= nlev; ++k) {
    EXPECT_DOUBLE_EQ(work_->qji_tn(k, kLon0 - 1, kLat0), kSentinel)
        << "qjoule_tn 写了 lon0 之外的列 @k=" << k;
    EXPECT_DOUBLE_EQ(work_->qji_tn(k, kLon0, kLat0 - 1), kSentinel)
        << "qjoule_tn 写了本次调用之外的纬带 @k=" << k;
  }
}

// Key E=0 property: when ui/vi/wi are all 0, qji_tn remains nonzero due to neutral wind terms
// and real lam1 values (since WP3-2). Refutes the claim that "E=0 => this heating can be skipped",
// which was used when this kernel previously had no call site.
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
// qjion (qjion.F): ion chemistry heating accumulates (+=) into work->qtotal
// ---------------------------------------------------------------------------

namespace {

// Zero every chemistry/rate field read by qjion (setting nonzero xnmbar/xnmbari to avoid div-by-zero),
// so qphoto and qic depend solely on the term enabled by each test. Thorough zeroing is required
// since qic contains products like ne_avg*rk19*xiop2p where 0*NaN remains NaN.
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

// Zero-source limit: all seven ionization rates 0 -> qphoto=0; all chemistry terms 0 ->
// term1+term2=0, clamped to 1e-20 at qjion.F:110. Geometric mean sqrt(1e-20*1e-20)=1e-20, so
// qtotal += 0 + 1e-20 at each level. Pins the 1e-20 floor on qic; without max, qtotal stays 0.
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

// Accumulation rather than overwrite: preset qtotal=5.0 and enable only qo2p=1 (qtot=1) with
// xnmbari=1e13. Then qphoto = 1*0.05*35*avo*evergs/1e13, so each level of qtotal becomes
// 5.0+qphoto (chemistry term remains clamped at negligible 1e-20). qphoto ~0.169 is comparable
// to preset 5.0, so "+=" vs "=" differs by 5.0 (far above floating-point tolerance).
TEST_F(ChemistryTest, QjionAccumulatesPhotoHeatingOntoExistingQtotal) {
  const int nlev = grid_.Nlevp1();
  const int t = state_->itp;
  const int lat = kLat0;
  const double kXnmbari = 1.0e13;
  const double kPreSet = 5.0;
  ZeroQjionInputs(*state_, work_.get(), nlev, t, kXnmbari);
  for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
    for (int k = 1; k <= nlev; ++k) {
      work_->qo2p(k, i, lat) = 1.0;  // qtot = 1; other six species remain 0
      work_->qtotal(k, i, lat) = kPreSet;
    }
  }

  tiegcm::IonChemistryHeating(*constants_, *state_, t, 1, nlev, kLon0, kLon1,
                              lat, work_.get());

  // qphoto = qtot * 0.05 * 35 * avo * evergs / xnmbari (qjion.F:82-84).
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
// comp_n2d (comp_n2d.F): N(2D) sources/sinks and two boundary conditions
// ---------------------------------------------------------------------------

namespace {

// Fill the six rate/heating fields and five species read by comp_n2d so each term is distinguishable:
// qtef/ne/n2p/nop vary with k (qtef and ne interface averages use k and k+1, exposing neighbor
// misindexing), others are constant. Time level is specified by caller; the time-level test alters the other slot.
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

// Constants in the closed form below are restated independently: brn2d=0.6, rmass_n2d=14
// (comp_n2d.F:24-26), 1/32, 1/16, 1/30 (1/rmass for the three species), beta4=7.0e-13,
// beta6=7.0e-11, beta7=1.06e-5, rk10=1.3e-10, and branching ratios 0.85 and 0.9 (in comp_n2d.F:122-134).
constexpr double kBrn2d = 0.6;
constexpr double kRmassN2d = 14.0;

// Electron density profile is monotonic in k with small adjacent differences so sqrt(ne(k)*ne(k+1))
// equals neither ne(k) nor ne(k+1), immediately exposing single-level substitution for the interface geometric mean.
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

// Verify every term is present with Fortran's sign convention: loss is negative.
// Closed-form coefficients use independent literals so typos in brn2d, 0.85/0.9, 1/30,
// or replacing sqrt(ne(k)ne(k+1)) with a single-level value are caught.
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
    // Top level is not written (Fortran `do k=lev0,lev1-1`); minor coefficients are also assembled only up to lev1-1.
    EXPECT_DOUBLE_EQ(data.prod(nlev, i, lat), kSentinel)
        << "comp_n2d 写了顶层 prod @i=" << i;
    EXPECT_DOUBLE_EQ(data.loss(nlev, i, lat), kSentinel)
        << "comp_n2d 写了顶层 loss @i=" << i;
  }
}

// Lower boundary is pure Dirichlet (A=0, B=1) with C equal to the photochemical equilibrium ratio;
// upper boundary is zero flux (ubc=0). Checks both values and bounds: all three lbc components
// and every ubc column must be written only on the requested latitude.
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

  // C = -rmass_n2d/xnmbari * qtef(1)*brn2d / (xnmbari*(beta2*o2/32 + beta4*o1/16 +
  // beta6*no/30) + beta7 + beta5*ne(1)). Denominator uses ne(1) directly rather than interface
  // geometric mean (unlike sqrt in prod/loss), so ne(1)=4*(1+0.5*1)=6 here.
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

// comp_n2d reads the time level supplied by the caller (dynamics.F passes itp). Filling itc
// with completely different values must not alter output; conversely calling with itc must
// change output (ensuring the first check is not vacuously true by ignoring inputs). Same trap
// as omega in AdvanceMinor: wrong time level does not crash, just lags chemistry by one step.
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
// comp_n4s (comp_n4s.F): N(4S) sources/sinks and two boundary conditions
// ---------------------------------------------------------------------------

namespace {

// Input configuration for comp_n4s. Values deliberately differ from comp_n2d (`xnmbar` and
// `xnmbari` are distinct so the lbc formula using only xnmbari cannot masquerade as the
// prod/loss formula using only xnmbar; `n2/nplus/o2p/beta8/beta17` are unique to n4s).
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
// Written this step by minor_n2d, differing by 75x from the previous step's value.
constexpr double kN4sN2dItc = 0.012;
constexpr double kN4sN2dItp = 0.9;

[[nodiscard]] double N4sNe(int k) { return 4.0 * (1.0 + 0.5 * k); }
[[nodiscard]] double N4sBeta8(int k) { return 4.0e-12 * (1.0 + 0.1 * k); }
[[nodiscard]] double N4sNeAvg(int k) { return 0.5 * (N4sNe(k) + N4sNe(k + 1)); }
[[nodiscard]] double N4sNeSqrt(int k) {
  return std::sqrt(N4sNe(k) * N4sNe(k + 1));
}

// Closed-form constants restated independently from comp_n4s.F:122-156: `1-brn2d` (N2 ionization
// fraction to N4S, complementary to brn2d in comp_n2d), branching ratios 0.15 and 1.1 (vs 0.85
// and 0.9 for N2D), beta4=7.0e-13, beta7=1.06e-5, rk4=1.0e-10, rk6=4.0e-10, rk8=1.0e-12,
// rmass_n4s=14, and 1/14, 1/32, 1/16, 1/30, 1/28.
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

// `rk4*o2p` is outside the parentheses -- the two Fortran terms scale differently (one
// multiplies by xnmbar, one does not); putting it inside differs by a factor of xnmbar.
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

// All four production and two loss branches match within 1e-12 relative tolerance. Catches
// `brn2d` instead of `1-brn2d`, 0.85/0.9 copied from comp_n2d instead of 0.15/1.1, sqrt
// instead of arithmetic mean in the beta5 term (both interface averages coexist in this
// function), moving `rk4*o2p` inside parentheses, or dropping `n2` from `rk2`.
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
    // Lower boundary is likewise pure Dirichlet (A=0, B=1) with C from photochemical equilibrium; upper boundary is zero flux.
    EXPECT_DOUBLE_EQ(data.lbc(1, i, lat), 0.0) << "A 不是 0 @i=" << i;
    EXPECT_DOUBLE_EQ(data.lbc(2, i, lat), 1.0) << "B 不是 1 @i=" << i;
    EXPECT_NEAR(data.lbc(3, i, lat), N4sLbcC(),
                1.0e-12 * std::abs(N4sLbcC()))
        << "C 不对 @i=" << i;
    EXPECT_DOUBLE_EQ(data.ubc(i, lat), 0.0) << "顶边界不是零通量 @i=" << i;
  }
}

// n2d is read at itc (dynamics.F:524, commented "from sub comp_n2d"): the value just written
// this step by minor_n2d. Setting itp to 75x must not affect output; conversely zeroing itc
// must remove the n2d branch from the four production terms. Miswiring the order will not
// crash, just feed N4S a day-old N2D -- which is what this wiring check pins down.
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

  // Set the itp slot to an absurd value: output must remain bit-identical.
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

  // Zeroing itc: the entire n2d branch (including beta4/beta5/beta7) must vanish.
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
// comp_no (comp_no.F): NO sources/sinks and two boundary conditions
// ---------------------------------------------------------------------------

namespace {

// comp_no takes only eight arguments and does not receive `no` itself -- its loss is written
// as xnmbar times rates rather than times its own mixing ratio. Uses 2.0e11/2.5e11 (distinct
// from previous species groups) so substituting xnmbari for xnmbar shows up immediately.
// The two time levels of n4s and n2d are populated distinctly (see next test).
constexpr double kNoXnmbar = 2.0e11;
constexpr double kNoXnmbari = 2.5e11;
constexpr double kNoO1 = 0.4;
constexpr double kNoO2 = 0.2;
constexpr double kNoN2 = 0.78;
constexpr double kNoO2p = 0.06;
constexpr double kNoN4sItp = 0.02;   // Read by comp_no
constexpr double kNoN2dItc = 0.012;   // Read from itc
constexpr double kNoPoison = 5.0;     // Absurd value seeded in the other time level
constexpr double kNoBeta2 = 2.0e-11;
constexpr double kNoBeta3 = 3.0e-13;
constexpr double kNoBeta17 = 1.0e-11;
// Product of nob=4.0e6 (cons.F:39) and rmass_no=30 divided by lower-interface xnmbari.
constexpr double kNoLbcC = -4.0e6 * 30.0 / kNoXnmbari;

[[nodiscard]] double NoBeta1(int k) { return 1.0e-16 * (1.0 + 0.1 * k); }
[[nodiscard]] double NoBeta8(int k) { return 4.0e-12 * (1.0 + 0.1 * k); }
[[nodiscard]] double NoBeta9(int k) { return 1.0e-11 * (1.0 + 0.2 * k); }
[[nodiscard]] double NoBeta9n(int k) { return 1.0e-12 * (1.0 + 0.3 * k); }

// Closed form restated independently from comp_no.F:99-119: 1/32, 1/16, 1/30, 1/28, and
// 1/14 (rmassinv for both n4s and n2d is 1/14), beta6=7.0e-11, rk5=4.4e-10.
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

// Verify three structural features together: lower boundary C is `-nob*rmass_no/xnmbari`
// (not the photochemical equilibrium ratio of the previous two species), production has two
// powers of xnmbar (quadratic and cubic), and loss has three scaling regimes (times xnmbar,
// unscaled interface average, and standalone rk5*o2p). beta8/beta9/beta9n vary with k so
// single-level substitution fails immediately.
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

// Two time levels mixed in the same argument list: `n2d` from itc (written this step by
// minor_n2d, dynamics.F:573) and `n4s` from itp (previous step, dynamics.F:572). Poisoning
// the unread slots with 5.0 (two orders larger) must not change output; zeroing each active
// slot must change output. Unique trap in comp_no: the prior two species read itp throughout.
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

  // Poison the complementary slots again (n4s at itc, n2d at itp): both must be ignored.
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

  // Zero each active slot: both must cause a response, proving the stability above is not due to ignoring all inputs.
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

// ---- comp_ar / qjnno (WP4-4) ----

// Table from alloc_ar (comp_ar.F:111-119): 29-entry Ar mixing ratio spaced by 0.5 km.
// Restated independently here without referencing the implementation copy.
constexpr double kArTable[] = {
    1.164e-02, 1.074e-02, 9.443e-03, 7.905e-03, 6.342e-03,
    4.927e-03, 3.737e-03, 2.776e-03, 2.017e-03, 1.430e-03,
    9.855e-04, 6.575e-04, 4.229e-04, 2.613e-04, 1.548e-04,
    8.797e-05, 4.806e-05, 2.535e-05, 1.298e-05, 6.488e-06,
    3.184e-06, 1.541e-06, 7.381e-07, 3.511e-07, 1.662e-07,
    7.840e-08, 3.689e-08, 1.733e-08, 7.436e-09};

// Inputs for qjnno. beta1/beta2/beta3/beta5 all vary with k so any level misindexing fails immediately.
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

// Closed form restated independently from qjnno.F:36-43: evergs=1.602e-12, avo=6.023e23,
// reciprocal molar masses 1/32, 1/16, 1/30, 1/14, five exothermicities 1.4/2.68/1.84/2.38/5.63 (eV),
// beta4=7.0e-13, beta6=7.0e-11. Three toggle parameters allow closed-form checks when zeroing
// one input; ne_scale acts only on electrons in the beta5 term.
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

// qtotal increment from deltaq (qjnno.F:53-65): interior levels use the geometric mean of adjacent
// levels with 1e-20 floor applied to the product; endpoints use 1.5*delta - 0.5*delta_neighbor
// slope extrapolation. dq uses Fortran 1-based indexing ([0] unused).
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

// Interpolation in alloc_ar (comp_ar.F:121). The one-day grid has zibot=-7, dlev=0.25,
// zitop=7, nlevp1=57, while the table has 29 points at 0.5 km steps over -7..7 -- covering
// the column exactly: odd levels hit table nodes, even levels fall halfway between nodes.
// Midpoints in log space are geometric means, so both are hand-computable. No out-of-table
// extrapolation is needed, testing interpolation, exp, and table endpoints (a half-step offset
// shifts the entire profile by a geometric mean).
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
  // Top level (k=57) is the last table entry; the entire profile decreases monotonically.
  EXPECT_NEAR(profile[static_cast<std::size_t>(nlev - 1)], kArTable[28],
              1.0e-12 * kArTable[28]);
  for (int k = 1; k < nlev; ++k) {
    EXPECT_LT(profile[static_cast<std::size_t>(k)],
              profile[static_cast<std::size_t>(k - 1)])
        << "廓线在第 " << k + 1 << " 层不单调";
  }
}

// comp_ar has only three lines of arithmetic: lbc=(0,1,-sqrt(g1*g2)), ubc=0, and sources/sinks
// identically 0. Check arithmetic and sign with a synthetic two-level profile (4 and 9 -> C = -6),
// then verify it reads the first two levels on the real profile. Zeroing covers the whole column
// (`ar_prod = 0.` at comp_ar.F:48-49), including the top level, unlike comp_n2d/n4s/no which stop at lev1-1.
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

  // Real profile: C = -sqrt(g1*g2), where g1 and g2 were verified above to be table node 1
  // and midpoint 1-2 geometric mean, matching -1.1408e-2 directly.
  const std::vector<double> profile = tiegcm::ArgonGlcmProfile(grid_);
  const double want = -std::sqrt(profile[0] * profile[1]);
  data.lbc.Fill(kSentinel);
  tiegcm::CompAR(profile, kLon0, kLon1, lat, &data);
  EXPECT_NEAR(data.lbc(3, kLon0, lat), want, 1.0e-15 * std::abs(want));
  EXPECT_NEAR(data.lbc(3, kLon0, lat), -1.1408e-2, 1.0e-6);
}

// Checks three structural properties together: accumulation rather than overwrite (qtotal seeded
// with a k-varying baseline), distinct interior vs. endpoint formulas (geometric mean vs
// 1.5*delta - 0.5*delta_neighbor), and modifying only the requested latitude. The endpoint formula
// is critical: Fortran populates deltaq only up to lev1-1 and extrapolates the top level from
// lev1-1 and lev1-2; using geometric mean there would read uninitialized delta(lev1).
TEST_F(ChemistryTest, NoChemistryHeatingAddsGeometryMeanInteriorAndSlopeEnds) {
  const int nlev = grid_.Nlevp1();
  FillQjnnoInputs(grid_, *state_, *work_);
  const std::vector<double> dq = DeltaqTable(nlev, kQN4sItp, kQN2dItc, 1.0);
  ASSERT_GT(dq[1], 0.0) << "输入填错了：deltaq 全为零，下面什么都判不出来";

  // Baseline varies with k to expose level misindexing; other latitudes in qtotal remain unchanged.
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
  // Endpoints indeed use the alternate formula: a geometric mean at the top level would read
  // unpopulated delta(lev1), differing between 1.5*delta - 0.5*delta_neighbor and sqrt(delta(lev1-1)*delta(lev1)).
  EXPECT_NE(AdditionAt(dq, nlev, nlev), AdditionAt(dq, nlev - 1, nlev))
      << "顶层与内部的公式撞成了一条，判不出差别";
  for (int k = 1; k <= nlev; ++k) {
    const double base = 1.0e7 * (1.0 + 0.37 * k);
    EXPECT_DOUBLE_EQ(work_->qtotal(k, kLon0, lat + 1), base)
        << "qjnno 动了别的纬度 k=" << k;
  }
}

// Time levels: `n2d` from itc (dynamics.F:655 "from comp_n2d"), `no`/`n4s`/`ne`/`o2`/`o1`/`xnmbar`
// from itp (650-656). Verify baseline closed form first, poison all unread slots (output must be
// bitwise identical), then zero n2d(itc), n4s(itp), and ne(itp) individually (each must match its
// closed form, proving stability above was not due to ignoring inputs).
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

  // Zero each of the three inputs and verify closed form. Keep xnmbar nonzero since the beta5 term divides by it.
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

// All-zero deltaq: interior levels add sqrt(1e-20)=1e-10 from the product floor, while endpoints
// give 1.5*0-0.5*0=0. Distinguishes qjnno's clamping from qjion's, which clamps individual terms at
// 1e-20 and applies the geometric mean at endpoints as well.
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

// -- Synthetic column for comp_o2o ------------------------------------------
// Every field and rate varies linearly with k with distinct slopes so replacing an interface
// average with a single-level value or shifting k by 1 fails immediately. Two time levels differ:
// comp_o2o takes itp across its entire argument list (dynamics.F:940-948), so the other slot
// is poisoned with impossible values.
// Molecular weights below use literals from cons.F:63-64 (14/16/28/30/32) to catch typos in
// DerivedConstants; N(4S) is 14 rather than N2's 28, as noted under comp_n4s (doc 20 §6.17).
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
        // Poison the other time level with impossible values: comp_o2o must read none of them.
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

// Independent restatement of the six fs entries for major species (comp_o2o.F:75-136).
// `variant` encodes deliberately buggy transcriptions visible only by reading source:
//   0 Fortran exact
//   1 all four interface averages (rj/qo2p/qop/beta8) take single-level value k
//   2 electron density in bulk recombination uses arithmetic mean instead of sqrt(ne(k)*ne(k+1))
//   3 wrong molar masses: N(4S) as 28, NO as 16
//   4 xnmbar factor dropped on the beta8 term
struct O2oFs {
  double f11, f12, f21, f22, f10, f20;  // fs(row, ., col), row 1=O2 2=O, col 1/2/0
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

// Bitwise equality of two fs tables. No whole-Field comparison helper exists in this test file
// (ExpectBitwiseEqual lives in test_temperature.cc) and fs has 5 indices (isp, k, i, m, lat),
// so a 4-index helper is written here.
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

// Six entries match closed form, and the six He entries must be explicitly written zeros (pre-filled
// with sentinel: unchanged sentinel means kernel skipped them, whereas those six assignments are the
// entirety of comp_o2o.F:130-136). Top level k=nlev must stay untouched (Fortran loops up to lev1-1).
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

  // Self-check: closed form itself must not be zero or sentinel, lest matching be vacuous.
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

// Distinguish the two interface-averaging conventions: the four rates (rj/qo2p/qop/beta8) use
// arithmetic mean, while electron density in bulk recombination uses geometric mean
// sqrt(ne(k)*ne(k+1)) (comp_o2o.F:87). Both "averaging ne too" and "forgetting to average rates"
// are distinct bugs here; both must be caught while the exact closed form matches bitwise.
TEST_F(ChemistryTest, CompO2oAveragesInterfacesArithmeticallyForRates) {
  const int nlev = grid_.Nlevp1();
  FillO2OInputs(grid_, *state_, *work_);
  tiegcm::MajorChemistry fs(grid_, kLon0, kLon1, kLat0, kLat1);
  const int lat = kLat0;
  tiegcm::CompO2O(*constants_, *state_, state_->itp, *work_, 1, nlev, kLon0,
                  kLon1, lat, &fs);

  // Self-check that both buggy variants actually differ from the right answer on this column,
  // otherwise comparisons below would pass vacuously.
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
      // Single-level rates enter pox2/lo21 (rji), lo22/lox3 (qo2pi/qopi), and pox1 (beta8).
      if (fs.at(2, k, i, 1, lat) == single.f21) {
        FAIL() << "k=" << k << " 的 pox2 用的是单层速率，不是界面平均";
      }
      // Electron term enters only pox1 => only f20 changes.
      if (fs.at(2, k, i, 0, lat) == arith.f20) {
        FAIL() << "k=" << k << " 的电子密度是算术平均，不是 sqrt(ne*ne_next)";
      }
    }
  }
}

// Three molar masses and beta8 density factor: N(4S)=14 is easily "fixed" to N2's 28 and NO=30
// likewise, while beta8 is the sole interface-averaged term multiplied by xnmbar (comp_o2o.F:84-85).
// All three bugs alter values; exact closed form must match bitwise.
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

// Reads only the given time level. All twelve time-indexed arguments in Fortran take itp at
// dynamics.F:940-948 -- even o2p which elden just wrote to itc this step, unlike comp_no's mixed
// levels. Replace itc with plausible values (copy of itp): fs must stay bitwise identical; then
// zero ne at itp: some cells must change, proving inputs are actually read.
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

// comp_o2o is called per latitude in Fortran (dynamics.F:938-953); fs's last index is lat and
// its allocation covers only lat0:lat1 (likewise chemrates.F:154 has no latitude halo). Thus
// "writes only its own latitude" is observable: fill all three latitudes with sentinel, call only
// lat0, and lat1/lat2 must remain sentinel. Also the full longitude span must be written (too-narrow
// longitude bounds fail silently and leave stale values for neighboring tasks).
TEST_F(ChemistryTest, CompO2oWritesOnlyItsOwnLatitudeAndTheWholeLongitude) {
  const int nlev = grid_.Nlevp1();
  FillO2OInputs(grid_, *state_, *work_);
  tiegcm::MajorChemistry fs(grid_, kLon0, kLon1, kLat0, kLat1);
  for (int isp = 1; isp <= 3; ++isp) {
    fs.row(isp).Fill(kSentinel);
  }
  // Allocation bounds themselves should reject out-of-bounds writes; assert those here as well.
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

// duff toggle (chemrates.F:261): selects constant 5.0e-12 vs Duff et al. (2003) 6.2e-12*T/300
// for N(2D)+O2->NO+O rate beta2. Expected values are hand-calculated, not copied from code.
TEST_F(ChemistryTest, DuffSwitchSelectsBeta2Rate) {
  for (int k = 1; k <= grid_.Nlevp1(); ++k) {
    for (int i = kLon0 - 2; i <= kLon1 + 2; ++i) {
      state_->tn(k, i, kLat0, state_->itp) = 300.0;
      state_->te(k, i, kLat0, state_->itp) = 1000.0;
    }
  }
  // duff=false: constant (matches Fortran default).
  tiegcm::ChemRatesTdep(*state_, state_->itp, 1, grid_.Nlevp1(), kLon0, kLon1,
                        kLat0, 70.0, 1.0, false, work_.get());
  EXPECT_DOUBLE_EQ(work_->beta2(3, kLon0, kLat0), 5.0e-12);
  // duff=true: mathematically 6.2e-12 at tn=300 and 1.24e-11 at tn=600.
  // Use DOUBLE_EQ (allowing a few ULPs) rather than bitwise -- hand-calculated expectation.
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

// joulefac is a linear multiplier on qji_tn (qjoule.F:137-160; always 1.0 in GAMERA builds,
// from namelist in other builds): doubling joulefac on identical inputs must double output bitwise.

// ULP contract for vmath batched transcendentals (4-wide AVX2 libmvec, distinct algorithm from
// scalar): within a few ULPs of scalar (bound 16), and differs at least once across an input sweep
// (proving the vector path runs rather than being dead-code optimized out). Callers (PowC4 in
// diff_fac, Log10_4 in vni) take scalar tails by structure; only the 4-wide kernel is tested here.
// Production impact is documented in doc 20 §6.111 (ExpNeg4) and this diff_fac/vni batching.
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
