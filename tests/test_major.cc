// Unit tests for comp (comp.F:2-1048 plus advecl/filter_o2o, WP5-2).
// Pointwise comparison against Fortran lives in test_fortran_reference for
// O2/O1/HE; this file covers what pointwise comparison cannot catch: the block
// tridiagonal sweep itself (re-solving the assembled coefficients as a dense
// matrix), the three places where helium is "solved then overwritten at end of
// step", two nominal inputs (top level of tn and parameter xnmbar) that are
// never read, write ranges and time-level boundaries, the two time-smoothing
// weights, and the filter_o2o order.
//
// The grid uses the 5°x5°x0.5 setup from test_minor. Level count is set by
// (zitop-zibot)/dlev, and dlev is tied to horizontal resolution (resolution
// table in grid.cc), so even/odd level counts are obtained by shifting zibot:
// zibot=-7 gives nlev=28 (even km/kp swaps in the main loop), zibot=-6.5 gives
// nlev=27 (odd swaps). Those two Fortran slots alternate parity, and the upper
// boundary closure uses whichever slot remains in kp after the loop -- both
// parities must be checked against the dense solve to rule out "passing by
// coincidence".
//
// comp spans latitude bands (advection and 4th-order smoothing need i±2/lat±2),
// exchanges periodic columns and halos, and runs full-circle longitude ring
// filtering, so this binary uses MPI main and registers both np=1 and np=16;
// assertions are written over each task's lon0..lon1/lat0..lat1 with identical
// criteria across both ranks.
#include <gtest/gtest.h>
#include <mpi.h>

#include <Eigen/Dense>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "comp_o2o.h"
#include "constants.h"
#include "domain.h"
#include "global_filter.h"
#include "grid.h"
#include "major_species.h"
#include "qinite.h"
#include "state.h"
#include "test_data.h"
#include "workspace.h"

namespace {

using tiegcm::DerivedConstants;
using tiegcm::Domain;
using tiegcm::Field;
using tiegcm::Grid;
using tiegcm::GridSpec;
using tiegcm::MajorChemistry;
using tiegcm::MajorSpeciesEnvironment;
using tiegcm::MajorSpeciesScratch;
using tiegcm::RingFilterKind;
using tiegcm::State;
using tiegcm::ThermalWorkspace;

// Unphysical sentinel value marking "must not be written here".
constexpr double kSentinel = 1.0e99;
// Non-negative floor from comp.F:95. Three orders of magnitude larger than
// minor's 1e-12; this checks the constant used by comp itself.
constexpr double kSmall = 1.0e-9;
// Neutral temperature value. Top level tn(lev1) is given a **distinct** value:
// in Fortran it is missing (dt never writes lev1, which is why comp.F:362 has
// three special k==lev1-1 branches), so a unique value lets us verify whether
// comp ever reads it.
constexpr double kTn = 500.0;
constexpr double kTnTop = 6789.0;
constexpr double kMbar = 29.0;
constexpr double kO2 = 0.2;
constexpr double kO1 = 0.1;
constexpr double kHe = 1.0e-5;

// Hand-assembled fs (coefficient matrix from chemrates_module). Only the O2/O
// loss diagonals and one cross term plus two net production rows are nonzero:
// negative diagonal matches Fortran (fs(1,k,isp,isp) is loss, so `qk = ... - fs`
// at comp.F:512 **adds** a positive number to the diagonal). The helium row is
// left zero, matching the hardcoded 0 at comp_o2o.F:130-136 -- helium is still
// solved, only clamped back to pshelb at end of step.
constexpr double kO2Loss = -0.2;
constexpr double kO1Loss = -0.3;
constexpr double kCross = 0.01;
constexpr double kO2Prod = 1.0e-3;
constexpr double kO1Prod = 2.0e-3;

Grid GridWithZibot(const double zibot) {
  GridSpec spec;
  spec.dlat_deg = 5;
  spec.dlon_deg = 5;
  spec.dlev = 0.5;
  spec.zibot = zibot;
  spec.zitop = 7;
  spec.nres_grid = 5;
  auto grid = Grid::FromSpec(spec);
  if (!grid) {
    throw std::runtime_error(grid.error());
  }
  return *grid;
}

class MajorSpeciesTest : public ::testing::Test {
 protected:
  void SetUp() override { Init(-7.0); }

  void Init(const double zibot) {
    grid_ = GridWithZibot(zibot);
    constants_ = std::make_unique<DerivedConstants>(grid_, 30, 0);
    int size = 1;
    int rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    const auto decomposition = tiegcm::testing::Decompose(size, rank);
    if (!decomposition) {
      GTEST_SKIP() << size << " 个进程拆不成接近正方形的经纬分解";
    }
    ntask_lon_ = decomposition->ntask_lon;
    ntask_lat_ = decomposition->ntask_lat;
    auto domain =
        Domain::Create(grid_, ntask_lon_, ntask_lat_, decomposition->rank_lon,
                       decomposition->rank_lat);
    ASSERT_TRUE(domain.has_value()) << domain.error();
    domain_ = *domain;
    lon0_ = domain_->Lon0();
    lon1_ = domain_->Lon1();
    lat0_ = domain_->Lat0();
    lat1_ = domain_->Lat1();
    lev0_ = 1;
    lev1_ = grid_.Nlevp1();
    nlev_ = lev1_ - lev0_ + 1;
    ASSERT_GT(nlev_, 4);

    state_ = std::make_unique<State>(grid_, lon0_, lon1_, lat0_, lat1_);
    work_ =
        std::make_unique<ThermalWorkspace>(grid_, lon0_, lon1_, lat0_, lat1_);
    fs_ = std::make_unique<MajorChemistry>(grid_, lon0_, lon1_, lat0_, lat1_);
    scratch_ = std::make_unique<MajorSpeciesScratch>(grid_, lon0_, lon1_, lat0_,
                                                     lat1_);
    // The dense-matrix check below reads the assembled block coefficients; model
    // advance does not read them, so this is disabled by default.
    scratch_->keep_blocks = true;
  }

  // "No extra forcing" configuration: major species and their n-1 levels are
  // constant fields, winds and omega are all 0 (so advection and 4th-order
  // smoothing are 0), and horizontal diffusion (hdo2/hdo1/hdhe) stays at its
  // constructor-initialized 0. The itc level is left for the kernel to write;
  // tests paint sentinels on it as needed.
  void FillQuietBase() {
    for (int t = 0; t < 2; ++t) {
      for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
        for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
          for (int k = lev0_; k <= lev1_; ++k) {
            state_->tn(k, i, j, t) = (k == lev1_) ? kTnTop : kTn;
            state_->o2(k, i, j, t) = kO2;
            state_->o1(k, i, j, t) = kO1;
            state_->he(k, i, j, t) = kHe;
            state_->o2_nm(k, i, j, t) = kO2;
            state_->o1_nm(k, i, j, t) = kO1;
            state_->he_nm(k, i, j, t) = kHe;
            state_->mbar(k, i, j, t) = kMbar;
            state_->barm(k, i, j, t) = kMbar;
            state_->xnmbar(k, i, j, t) = 1.0e11;
            state_->un(k, i, j, t) = 0.0;
            state_->vn(k, i, j, t) = 0.0;
            state_->omega(k, i, j, t) = 0.0;
          }
        }
      }
    }
    work_->tlbc.Fill(kTn);
    FillFs(kO2Loss, kO1Loss, kCross, kO2Prod, kO1Prod);
  }

  // Fill fs as an analytic constant version (top level k=lev1 left 0, matching
  // comp_o2o writing only up to lev1-1).
  void FillFs(const double o2_loss, const double o1_loss, const double cross,
              const double o2_prod, const double o1_prod) {
    for (int lat = lat0_; lat <= lat1_; ++lat) {
      for (int i = lon0_; i <= lon1_; ++i) {
        for (int k = lev0_; k <= lev1_ - 1; ++k) {
          for (int isp = 1; isp <= 3; ++isp) {
            for (int m = 0; m <= 3; ++m) {
              fs_->at(isp, k, i, m, lat) = 0.0;
            }
          }
          fs_->at(1, k, i, 1, lat) = o2_loss;
          fs_->at(1, k, i, 2, lat) = cross;
          fs_->at(2, k, i, 1, lat) = cross;
          fs_->at(2, k, i, 2, lat) = o1_loss;
          fs_->at(1, k, i, 0, lat) = o2_prod;
          fs_->at(2, k, i, 0, lat) = o1_prod;
        }
      }
    }
  }

  // Zonal non-uniformity: ring filtering operates along **latitude circles**,
  // where a constant field is an identity op, so each circle must vary in
  // longitude before checking whether filtering ran.
  void RippleInLongitude() {
    for (int t = 0; t < 2; ++t) {
      for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
        for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
          for (int k = lev0_; k <= lev1_; ++k) {
            const double ripple = 1.0 + 0.01 * (i % 3);
            state_->o2(k, i, j, t) = kO2 * ripple;
            state_->o2_nm(k, i, j, t) = kO2 * ripple;
          }
        }
      }
    }
  }

  // Default to a **no-op filter** callback: block coefficients and solutions
  // are then raw solver outputs directly comparable to the dense solve. Tests
  // checking filtering substitute the real callback or a recording callback.
  [[nodiscard]] MajorSpeciesEnvironment Env(
      const bool real_filter = false) const {
    MajorSpeciesEnvironment env{
        constants_.get(),
        &grid_,
        &*domain_,
        ntask_lon_,
        ntask_lat_,
        [](Field<3>*, const int, const RingFilterKind) {},
        tiegcm::SpeciesBoundaryMatrix(constants_->Dz()),
        &work_->tlbc,
        false,
        {},
        81};  // Synthetic grid has no calendar; use nominal day=81 (bitwise identical across days when eddy_dif=0).
    if (real_filter) {
      env.filter = tiegcm::MakeGlobalRingFilter(*constants_, grid_, *domain_,
                                                ntask_lon_);
    }
    return env;
  }

  void Advance(const bool real_filter = false) {
    tiegcm::AdvanceMajorSpecies(Env(real_filter), *fs_, scratch_.get(), *work_,
                                state_.get());
  }

  // All six output fields across the write range, for whole-output comparison
  // between two runs.
  [[nodiscard]] std::vector<double> Snapshot() const {
    std::vector<double> out;
    for (int j = lat0_; j <= lat1_; ++j) {
      for (int i = lon0_; i <= lon1_; ++i) {
        for (int k = lev0_; k <= lev1_; ++k) {
          out.push_back(state_->o2(k, i, j, state_->itc));
          out.push_back(state_->o1(k, i, j, state_->itc));
          out.push_back(state_->he(k, i, j, state_->itc));
          out.push_back(state_->o2_nm(k, i, j, state_->itc));
          out.push_back(state_->o1_nm(k, i, j, state_->itc));
          out.push_back(state_->he_nm(k, i, j, state_->itc));
        }
      }
    }
    return out;
  }

  // Paint sentinels across the entire itc slice (including halos) of the six
  // output fields to detect out-of-range writes.
  void PoisonItc() {
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        for (int k = lev0_; k <= lev1_; ++k) {
          state_->o2(k, i, j, state_->itc) = kSentinel;
          state_->o1(k, i, j, state_->itc) = kSentinel;
          state_->he(k, i, j, state_->itc) = kSentinel;
          state_->o2_nm(k, i, j, state_->itc) = kSentinel;
          state_->o1_nm(k, i, j, state_->itc) = kSentinel;
          state_->he_nm(k, i, j, state_->itc) = kSentinel;
        }
      }
    }
  }

  [[nodiscard]] double solved(const int isp, const int k, const int i) const {
    if (isp == 1) return scratch_->o2_upd(k, i, lat1_);
    if (isp == 2) return scratch_->o1_upd(k, i, lat1_);
    return scratch_->he_upd(k, i, lat1_);
  }

  Grid grid_;
  std::unique_ptr<DerivedConstants> constants_;
  std::optional<Domain> domain_;
  std::unique_ptr<State> state_;
  std::unique_ptr<ThermalWorkspace> work_;
  std::unique_ptr<MajorChemistry> fs_;
  std::unique_ptr<MajorSpeciesScratch> scratch_;
  int ntask_lon_ = 1;
  int ntask_lat_ = 1;
  int lon0_ = 1;
  int lon1_ = 1;
  int lat0_ = 1;
  int lat1_ = 1;
  int lev0_ = 1;
  int lev1_ = 1;
  int nlev_ = 1;
};

// The block tridiagonal sweep itself. Assemble the kernel's pk/qk/rk/fk
// (with lower boundary folded into qk/fk and pk zeroed, and upper boundary
// ratio-folded into qk with rk zeroed) into a dense matrix of order 3(nlev-1),
// solve directly with Eigen, and compare pointwise against the kernel's Thomas
// result. This is the only independent check of the sweep itself: alternating
// km/kp slots, gama/zz recurrence, seeding top upd=0, and the subsequent ratio
// closure -- any misindexing would throw the solution off across multiple
// levels and could never stay within 1e-9 of the dense solve.
// dlev is tied to horizontal resolution, so both parities come from zibot:
// -7 gives 28 swaps and -6.5 gives 27 swaps.
TEST_F(MajorSpeciesTest, BlockSweepMatchesADenseSolveOfTheSameSystem) {
  for (const double zibot : {-7.0, -6.5}) {
    Init(zibot);
    ASSERT_LE(lev1_ - lev0_, 60) << "稠密对照的矩阵太大了";
    ASSERT_EQ((lev1_ - lev0_) % 2 == 0, zibot == -7.0)
        << "这一档的换槽次数奇偶不对，两条就重复了";
    FillQuietBase();
    Advance();

    const int nunk = (lev1_ - 1 - lev0_ + 1) * 3;  // k=lev0..lev1-1, 3 per level
    for (int i = lon0_; i <= lon1_; ++i) {
      Eigen::MatrixXd a = Eigen::MatrixXd::Zero(nunk, nunk);
      Eigen::VectorXd b(nunk);
      for (int k = lev0_; k <= lev1_ - 1; ++k) {
        for (int isp = 1; isp <= 3; ++isp) {
          const int row = (k - lev0_) * 3 + (isp - 1);
          b(row) = scratch_->block_f(k, i, isp);
          for (int m = 1; m <= 3; ++m) {
            const int col_same = (k - lev0_) * 3 + (m - 1);
            // pk multiplies x(k-1), qk multiplies x(k), rk multiplies x(k+1).
            // Column m of all three blocks corresponds to "species m of the
            // unknown", so the column index must be (level, m) rather than row.
            if (k - 1 >= lev0_) {
              a(row, (k - 1 - lev0_) * 3 + (m - 1)) +=
                  scratch_->block_p(k, i, isp, m);
            }
            a(row, col_same) += scratch_->block_q(k, i, isp, m);
            if (k + 1 <= lev1_ - 1) {
              a(row, (k + 1 - lev0_) * 3 + (m - 1)) +=
                  scratch_->block_r(k, i, isp, m);
            }
          }
        }
      }
      const Eigen::VectorXd x = a.partialPivLu().solve(b);
      for (int k = lev0_; k <= lev1_ - 1; ++k) {
        for (int isp = 1; isp <= 3; ++isp) {
          // Skip the helium row: `he_upd = pshelb` at end of step (comp.F:923)
          // overwrites the solved values wholesale, leaving background values in
          // scratch. The helium equation is still part of these coefficients --
          // it forms the third column group of this 3(nlev-1)-unknown system,
          // so matching O2/O already proves it was included.
          if (isp == 3) continue;
          const int row = (k - lev0_) * 3 + (isp - 1);
          const double want = solved(isp, k, i);
          EXPECT_NEAR(x(row), want, 1.0e-9 * std::max(1.0, std::abs(want)))
              << "zibot=" << zibot << " 的块扫描在 k=" << k << " i=" << i
              << " isp=" << isp << " 与稠密解不一致";
        }
      }
    }
  }
}

// Verify three helium facts together: `he_upd = pshelb` at end of step is a
// whole-array op (writing halos too, comp.F:923-926), it overwrites the
// **solved** values, and final normalization leaves only a ~1e-16 residual.
// The check is intentionally two-way: inject an absurd source/sink into helium's
// own equation (which genuinely enters the solve -- both the He row of qk and
// the He component of fk read it), yet output He must stay at background while
// O2/O must move (the inverse of the same 3x3 block propagates the perturbation;
// otherwise "He didn't move" could mean nobody read it). he_nm uses the
// smoothed combination (0.025*(he_nm+he_upd)+0.95*he with he_upd=pshelb), so it
// is likewise independent of the He equation -- confirming that `henm_upd =
// pshelb` is completely overwritten by time smoothing (except in halos).
TEST_F(MajorSpeciesTest, HeliumEquationIsSolvedButTheOutputIsTheBackground) {
  FillQuietBase();
  Advance();
  const std::vector<double> quiet = Snapshot();
  // Smoothed n-1 helium level: he_nm(itp)=he(itp)=kHe, he_upd=pshelb.
  const double want_henm =
      constants_->DtsmoothDiv2() * (kHe + tiegcm::kPshelb) +
      constants_->Dtsmooth() * kHe;

  // Helium row: add a large loss to its own diagonal (qk has -fs, so -3.0 adds
  // +3 to the diagonal). Large enough to alter the whole 3x3 block inverse
  // without pushing o2+o1+he > 1 and pulling the normalization denominator away
  // from 1 (which would make he=pshelb/normalize depart from background).
  FillFs(kO2Loss, kO1Loss, kCross, kO2Prod, kO1Prod);
  for (int lat = lat0_; lat <= lat1_; ++lat) {
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = lev0_; k <= lev1_ - 1; ++k) {
        fs_->at(3, k, i, 3, lat) = -3.0;
      }
    }
  }
  Advance();
  const std::vector<double> poisoned = Snapshot();

  ASSERT_EQ(quiet.size(), poisoned.size());
  std::size_t moved = 0;
  for (std::size_t n = 0; n < quiet.size(); ++n) {
    const double reference = (n % 6 == 5) ? want_henm : tiegcm::kPshelb;
    if (n % 6 == 2 || n % 6 == 5) {  // he and he_nm slots
      EXPECT_NEAR(poisoned[n], quiet[n], 1.0e-12 * std::abs(quiet[n]))
          << "第 " << n << " 点的氦随氦方程变了 ⇒ 步末那次 pshelb 钳位没跑";
      EXPECT_NEAR(quiet[n], reference, 1.0e-12 * std::abs(reference))
          << "第 " << n << " 点的氦不是背景值那一条路子";
    } else {
      moved += (quiet[n] != poisoned[n]) ? 1u : 0u;
    }
  }
  EXPECT_GT(moved, 0u) << "灌了氦的方程，O2/O1 却一点没动 ⇒ 氦那行根本没进块";
}

// The three special branches for "EKS to account for TN(lev1)=missing" at
// comp.F:362: diff_fac's k==lev1 branch uses tn(lev1-1), wks1's k==lev1-1
// branch uses tn(k)=tn(lev1-1), and ep's k==lev1-1 branch drops the thermal
// diffusion term altogether. All three share the property of **never reading
// tn(lev1)**. The fixture sets the top level of tn to a unique 6789 K, so
// "modifying it leaves the output bitwise unchanged" proves this; applying the
// same perturbation to tn(lev1-1) must move the output, otherwise "never read"
// could just mean nothing reads tn at all.
TEST_F(MajorSpeciesTest, NeverReadsTheMissingTopTemperatureLevel) {
  FillQuietBase();
  Advance();
  const std::vector<double> base = Snapshot();

  for (int t = 0; t < 2; ++t) {
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        state_->tn(lev1_, i, j, t) = 1.2345e4;
      }
    }
  }
  Advance();
  const std::vector<double> top_poisoned = Snapshot();
  ASSERT_EQ(base.size(), top_poisoned.size());
  for (std::size_t n = 0; n < base.size(); ++n) {
    EXPECT_DOUBLE_EQ(top_poisoned[n], base[n])
        << "第 " << n << " 点变了 ⇒ comp 读了 tn 的顶层（那个 missing 的槽）";
  }

  // Same perturbation one level down: tn(lev1-1) is read by diff_fac(lev1),
  // wks1(k=lev1-1), and flx00, so the output must change.
  for (int t = 0; t < 2; ++t) {
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        state_->tn(lev1_ - 1, i, j, t) = 1.2345e4;
      }
    }
  }
  Advance();
  const std::vector<double> moved = Snapshot();
  bool changed = false;
  for (std::size_t n = 0; n < base.size(); ++n) {
    changed = changed || (moved[n] != base[n]);
  }
  EXPECT_TRUE(changed) << "改 tn(lev1-1) 输出不动 ⇒ tn 整场都没进方程";
}

// xnmbar is in comp's parameter list (comp.F:2/38), but in the entire tree only
// the enforce_n2 block reads it (lines 1004-1010), and here enforce_n2=.false.
// (input.F:321 default when omitted from namelist). So it is an unused
// argument -- scaling it by 7x must leave output bitwise identical. In the same
// block zpmid is only used there too, so the N2 log extrapolation is skipped as
// the flip side of the same coin.
TEST_F(MajorSpeciesTest, XnmbarIsAnArgumentThatIsNeverReadHere) {
  FillQuietBase();
  Advance();
  const std::vector<double> base = Snapshot();

  for (int t = 0; t < 2; ++t) {
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        for (int k = lev0_; k <= lev1_; ++k) {
          state_->xnmbar(k, i, j, t) *= 7.0;
        }
      }
    }
  }
  Advance();
  const std::vector<double> scaled = Snapshot();
  ASSERT_EQ(base.size(), scaled.size());
  for (std::size_t n = 0; n < base.size(); ++n) {
    EXPECT_DOUBLE_EQ(scaled[n], base[n])
        << "第 " << n << " 点变了 ⇒ 读到了 xnmbar（enforce_n2 那段本该是死的）";
  }
}

// Write range and time levels. comp writes only o2/o1/he and their *_nm at itc
// on lon0:lon1 x lat0:lat1 (including periodic columns owned by this task),
// never touching itp; Fortran's two mp_periodic_f3d calls on o2_upd/o1_upd are
// commented out (comp.F:961-965), leaving halos to advance.F:501-502 on the
// next step. The sole exception is the whole-array helium clamp at end of step
// -- it writes halos and he_nm too, so those two fields' itc outside the range
// must be pshelb rather than sentinel.
TEST_F(MajorSpeciesTest, WritesOnlyItcAndOnlyItsOwnColumnsExceptHelium) {
  FillQuietBase();
  PoisonItc();
  Advance();

  const int itp = state_->itp;
  const int itc = state_->itc;
  for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
    const bool inside_lat = (j >= lat0_ && j <= lat1_);
    for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
      const bool inside_lon = (i >= lon0_ && i <= lon1_);
      for (int k = lev0_; k <= lev1_; ++k) {
        // itp is the input time level; writing to it would overwrite the past
        // state used for the next step.
        EXPECT_DOUBLE_EQ(state_->o2(k, i, j, itp), kO2)
            << "comp 改了 o2 的 itp @k=" << k << " i=" << i << " j=" << j;
        EXPECT_DOUBLE_EQ(state_->o1(k, i, j, itp), kO1)
            << "comp 改了 o1 的 itp @k=" << k << " i=" << i << " j=" << j;
        if (!inside_lat || !inside_lon) {
          EXPECT_DOUBLE_EQ(state_->o2(k, i, j, itc), kSentinel)
              << "comp 写了写入范围外的 o2 @k=" << k << " i=" << i
              << " j=" << j;
          EXPECT_DOUBLE_EQ(state_->o1(k, i, j, itc), kSentinel)
              << "comp 写了写入范围外的 o1 @k=" << k << " i=" << i
              << " j=" << j;
          EXPECT_DOUBLE_EQ(state_->o2_nm(k, i, j, itc), kSentinel)
              << "comp 写了写入范围外的 o2_nm @k=" << k << " i=" << i
              << " j=" << j;
          EXPECT_DOUBLE_EQ(state_->o1_nm(k, i, j, itc), kSentinel)
              << "comp 写了写入范围外的 o1_nm @k=" << k << " i=" << i
              << " j=" << j;
          // Both helium fields are pshelb out-of-range: whole-array semantics of
          // `he_upd = pshelb`.
          EXPECT_DOUBLE_EQ(state_->he(k, i, j, itc), tiegcm::kPshelb)
              << "范围外的 he 不是 pshelb ⇒ 步末那次整数组钳位不是整数组 @k="
              << k << " i=" << i << " j=" << j;
          EXPECT_DOUBLE_EQ(state_->he_nm(k, i, j, itc), tiegcm::kPshelb)
              << "范围外的 he_nm 不是 pshelb @k=" << k << " i=" << i
              << " j=" << j;
        } else {
          EXPECT_TRUE(std::isfinite(state_->o2(k, i, j, itc)))
              << "写入范围内的 o2 不是有限数 @k=" << k << " i=" << i;
          EXPECT_NE(state_->o2(k, i, j, itc), kSentinel)
              << "写入范围内的 o2 没被写 @k=" << k << " i=" << i;
        }
      }
    }
  }
  // No other field may be touched by a single bit: tn's itc remains the constant
  // field set by the fixture, and n2 (State's copy is written by addiag) is not
  // in comp's write list -- n2 at comp.F:979 is local.
  EXPECT_DOUBLE_EQ(state_->tn(3, lon0_, lat0_, state_->itc), kTn);
}

// Composite check of the non-negative floor, time smoothing, and normalization
// blocks (comp.F:943-1034): the test recomputes the sequence from source order
// and compares **bitwise** against what the kernel wrote to State. Recomputation
// uses the unclamped, unnormalized solution saved in scratch (filtering is
// disabled by the fixture), pinning down three invariants at once:
//   - the floor is comp's 1e-9 (comp.F:95), not minor's 1e-12;
//   - order is "time-smooth first, then clamp, then normalize" -- smoothing uses
//     the **unclamped** solution, whereas clamped values feed into
//     n2 = 1-o2-o1-he and the normalization denominator;
//   - normalization divides (`o2 = o2/normalize`) rather than multiplying by a
//     precomputed reciprocal, and each of the two field groups uses its own
//     denominator.
// Bitwise equality holds because recomputation performs the exact same
// arithmetic in the same order. Forcing uses a noticeably excessive negative
// production so several points actually hit the floor (otherwise the first
// invariant is untested, backed by the count assertion).
TEST_F(MajorSpeciesTest, FloorThenSmoothThenNormalizeReproducesBitForBit) {
  FillQuietBase();
  FillFs(kO2Loss, kO1Loss, kCross, -5.0, -5.0);
  Advance();

  const int itp = state_->itp;
  const int itc = state_->itc;
  const double dts = constants_->Dtsmooth();
  const double dts2 = constants_->DtsmoothDiv2();
  int floored = 0;
  for (int lat = lat0_; lat <= lat1_; ++lat) {
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = lev0_; k <= lev1_; ++k) {
        const double o2u = scratch_->o2_upd(k, i, lat);
        const double o1u = scratch_->o1_upd(k, i, lat);
        const double heu = scratch_->he_upd(k, i, lat);
        double o2 = o2u;
        double o1 = o1u;
        double he = heu;
        double o2nm = dts2 * (state_->o2_nm(k, i, lat, itp) + o2u) +
                      dts * state_->o2(k, i, lat, itp);
        double o1nm = dts2 * (state_->o1_nm(k, i, lat, itp) + o1u) +
                      dts * state_->o1(k, i, lat, itp);
        double henm = dts2 * (state_->he_nm(k, i, lat, itp) + heu) +
                      dts * state_->he(k, i, lat, itp);
        floored +=
            (o2 < kSmall || o1 < kSmall || o2nm < kSmall || o1nm < kSmall) ? 1
                                                                           : 0;
        if (o2 < kSmall) o2 = kSmall;
        if (o1 < kSmall) o1 = kSmall;
        if (he < kSmall) he = kSmall;
        if (o2nm < kSmall) o2nm = kSmall;
        if (o1nm < kSmall) o1nm = kSmall;
        if (henm < kSmall) henm = kSmall;
        double n2 = 1.0 - o2 - o1 - he;
        double n2nm = 1.0 - o2nm - o1nm - henm;
        if (n2 < kSmall) n2 = kSmall;
        if (n2nm < kSmall) n2nm = kSmall;
        const double nz = o2 + o1 + he + n2;
        const double nzm = o2nm + o1nm + henm + n2nm;

        EXPECT_DOUBLE_EQ(state_->o2(k, i, lat, itc), o2 / nz)
            << "o2 @k=" << k << " i=" << i << " j=" << lat;
        EXPECT_DOUBLE_EQ(state_->o1(k, i, lat, itc), o1 / nz)
            << "o1 @k=" << k << " i=" << i << " j=" << lat;
        EXPECT_DOUBLE_EQ(state_->he(k, i, lat, itc), he / nz)
            << "he @k=" << k << " i=" << i << " j=" << lat;
        EXPECT_DOUBLE_EQ(state_->o2_nm(k, i, lat, itc), o2nm / nzm)
            << "o2_nm @k=" << k << " i=" << i << " j=" << lat;
        EXPECT_DOUBLE_EQ(state_->o1_nm(k, i, lat, itc), o1nm / nzm)
            << "o1_nm @k=" << k << " i=" << i << " j=" << lat;
        EXPECT_DOUBLE_EQ(state_->he_nm(k, i, lat, itc), henm / nzm)
            << "he_nm @k=" << k << " i=" << i << " j=" << lat;
      }
    }
  }
  EXPECT_GT(floored, 0) << "没有一个点被钳到下限 ⇒ 这个位形没驱动出负值";
}

// Two time-smoothing weights (comp.F:945-950): the new n-1 value is
// dtsmooth_div2*(old n-1 + step solution) + dtsmooth*itp read by this step,
// i.e. 0.025 and 0.95 (dtsmooth=0.95 in cons.F). Here we rule out both
// "0.5/0.5" and "dropping the itp term": it reads o2(itp) at the **same
// level**, whose name differs from o2nm_upd.
TEST_F(MajorSpeciesTest, TimeSmoothingUsesTheTwoNamedWeights) {
  FillQuietBase();
  Advance();
  const double dts = constants_->Dtsmooth();
  const double dts2 = constants_->DtsmoothDiv2();
  ASSERT_NEAR(dts, 0.95, 1.0e-15);
  ASSERT_NEAR(dts2, 0.025, 1.0e-15);

  const int itc = state_->itc;
  const int itp = state_->itp;
  for (int j = lat0_; j <= lat1_; ++j) {
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = lev0_; k <= lev1_ - 1; ++k) {
        // This step's solution (unclamped, unnormalized) is in scratch;
        // filtering is disabled by the fixture.
        const double want =
            dts2 * (state_->o2_nm(k, i, j, itp) + scratch_->o2_upd(k, i, j)) +
            dts * state_->o2(k, i, j, itp);
        // Normalization multiplies o2nm_upd by 1/normalize (~1, ~1 ulp diff), so
        // check relative 1e-12; either weight-dropping bug differs by ~1e-1 and
        // is easily caught.
        EXPECT_NEAR(state_->o2_nm(k, i, j, itc), want, 1.0e-12 * std::abs(want))
            << "时间平滑的权重不对 @k=" << k << " i=" << i << " j=" << j;
        const double half =
            0.5 * (state_->o2_nm(k, i, j, itp) + scratch_->o2_upd(k, i, j));
        const double other =
            dts2 * (state_->o2_nm(k, i, j, itp) + scratch_->o2_upd(k, i, j));
        EXPECT_GT(std::abs(state_->o2_nm(k, i, j, itc) - half),
                  1.0e-3 * std::abs(half))
            << "half 那种读法居然也对了";
        EXPECT_GT(std::abs(state_->o2_nm(k, i, j, itc) - other),
                  1.0e-3 * std::abs(other))
            << "丢掉 itp 那一项的读法居然也对了";
      }
    }
  }
}

// Two facts about filter_o2o: it is called **three times** (once each for O2,
// O1, He, comp.F:931-933), each time with order 1 (the 4th argument passed to
// ringfilter at comp.F:1132, not 3 as in dt/duv/minor) and kLinear (name is
// 'O2O', not 'OPLUS'). Passing order 3 does not error; it just over-damps two
// extra harmonics on polar latitude circles.
TEST_F(MajorSpeciesTest, FiltersThreeFieldsAtOrderOneLinear) {
  FillQuietBase();
  std::vector<std::pair<int, int>> seen;
  MajorSpeciesEnvironment env = Env();
  env.filter = [&seen, this](Field<3>* f, const int order,
                             const RingFilterKind kind) {
    seen.emplace_back(order, static_cast<int>(kind));
    // The callback receives the **full-circle longitude** staging buffer
    // (FilterRing first gathers this task's columns into
    // circle(lev0:lev1, 1:nlonp4, lat0:lat1) before calling), while latitude
    // remains this task's slice. For np=1 the two coincide, so only np16
    // distinguishes what was gathered.
    EXPECT_EQ(f->Origin()[0], lev0_);
    EXPECT_EQ(f->Origin()[1], 1);
    EXPECT_EQ(f->Origin()[2], lat0_);
    EXPECT_EQ(f->Extent()[0], static_cast<std::size_t>(nlev_));
    EXPECT_EQ(f->Extent()[1], static_cast<std::size_t>(grid_.Nlonp4()));
    EXPECT_EQ(f->Extent()[2], static_cast<std::size_t>(lat1_ - lat0_ + 1));
  };
  tiegcm::AdvanceMajorSpecies(env, *fs_, scratch_.get(), *work_, state_.get());
  ASSERT_EQ(seen.size(), 3u) << "filter_o2o 被调的次数不是三次";
  for (const auto& call : seen) {
    EXPECT_EQ(call.first, 1) << "阶数不是 1";
    EXPECT_EQ(call.second, static_cast<int>(RingFilterKind::kLinear))
        << "重构方式不是 kLinear";
  }
}

// In-band vs out-of-band boundary at the poles: ring filtering only touches
// latitudes within nlat_filter circles (`if (nchnk==0) return` at
// ringfilter.F:38), leaving out-of-band values bitwise unchanged. On a
// longitude-constant field the filter is an identity op, so we seed o2 with a
// zonal ripple first. Checks O2 and O1; He is excluded (constant pshelb).
TEST_F(MajorSpeciesTest, FilterTouchesOnlyThePolarBands) {
  FillQuietBase();
  RippleInLongitude();
  Advance();
  std::vector<double> unfiltered;
  for (int j = lat0_; j <= lat1_; ++j) {
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = lev0_; k <= lev1_; ++k) {
        unfiltered.push_back(state_->o2(k, i, j, state_->itc));
      }
    }
  }

  FillQuietBase();
  RippleInLongitude();
  Advance(/*real_filter=*/true);

  const int polar = constants_->NlatFilter();
  ASSERT_GT(polar, 0) << "nlat=" << grid_.Nlat()
                      << " 在 cons.F:331-361 里没有带";
  std::size_t n = 0;
  bool changed_in_band = false;
  int bands = 0;
  for (int j = lat0_; j <= lat1_; ++j) {
    const bool in_band = constants_->FilterChunks(j) != 0;
    EXPECT_EQ(in_band, j <= polar || j > grid_.Nlat() - polar)
        << "FilterChunks 与 nlat_filter 的带定义不一致 @j=" << j;
    bands += in_band ? 1 : 0;
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = lev0_; k <= lev1_; ++k, ++n) {
        const double now = state_->o2(k, i, j, state_->itc);
        if (!in_band) {
          EXPECT_DOUBLE_EQ(now, unfiltered[n])
              << "带外的 o2 被改了 @k=" << k << " i=" << i << " j=" << j;
        } else if (now != unfiltered[n]) {
          changed_in_band = true;
        }
      }
    }
  }
  // Polar bands exist only near the poles, so in np=16 decomposition middle
  // tasks have zero in-band rows; both "this test sees something" and "the
  // filter actually changed in-band values" require cross-task reduction. The
  // bitwise-unchanged out-of-band check is local and already verified per task
  // above.
  int total_bands = 0;
  int any_changed = 0;
  ASSERT_EQ(
      MPI_Allreduce(&bands, &total_bands, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD),
      MPI_SUCCESS);
  const int local_changed = changed_in_band ? 1 : 0;
  ASSERT_EQ(MPI_Allreduce(&local_changed, &any_changed, 1, MPI_INT, MPI_SUM,
                          MPI_COMM_WORLD),
            MPI_SUCCESS);
  EXPECT_GT(total_bands, 0) << "整颗地球上没有一个极区带";
  EXPECT_GT(any_changed, 0) << "带内的 o2 一点没被滤波改动";
}

TEST(EnforceN2Column, HandComputedExtrapolationMatchesFormula) {
  std::vector<double> n2 = {0.5, 0.3, 0.008, 0.004, 0.003};
  const std::vector<double> xn(5, 2.0e11);
  const std::vector<double> zp = {0.0, 0.5, 1.0, 1.5, 2.0};
  tiegcm::EnforceN2Column(n2, xn, zp, 0.5, 1.0 / 28.0, 1, 5);
  EXPECT_DOUBLE_EQ(n2[0], 0.5);
  EXPECT_DOUBLE_EQ(n2[1], 0.3);
  EXPECT_DOUBLE_EQ(n2[2], 0.008);
  EXPECT_DOUBLE_EQ(n2[3], 0.00021333333333333306);
  EXPECT_DOUBLE_EQ(n2[4], 5.6888888888888723e-06);
  // Full column >= 0.01: not triggered, returned unchanged.
  std::vector<double> calm = {0.5, 0.4, 0.3, 0.2, 0.1};
  tiegcm::EnforceN2Column(calm, xn, zp, 0.5, 1.0 / 28.0, 1, 5);
  EXPECT_DOUBLE_EQ(calm[2], 0.3);
  EXPECT_DOUBLE_EQ(calm[4], 0.1);
  // Trigger at top level: no cells above to modify, returned unchanged.
  std::vector<double> edge = {0.5, 0.4, 0.3, 0.2, 0.005};
  tiegcm::EnforceN2Column(edge, xn, zp, 0.5, 1.0 / 28.0, 1, 5);
  EXPECT_DOUBLE_EQ(edge[4], 0.005);
}

TEST_F(MajorSpeciesTest, EnforceN2OffEqualsOnWhenNeverTriggered) {
  // Run the same input with enforce_n2 off and on: when off, output is bitwise
  // identical (covered by XnmbarIsAnArgumentThatIsNeverReadHere); when on,
  // scaling xnmbar must change output (the enforce_n2 branch reads it).
  FillQuietBase();
  MajorSpeciesEnvironment base = Env();
  base.enforce_n2 = false;
  tiegcm::AdvanceMajorSpecies(base, *fs_, scratch_.get(), *work_,
                              state_.get());
  const std::vector<double> off = Snapshot();
  // Switch enabled with xnmbar unchanged: matches off (the flag itself changes
  // no values, it only allows reading xnmbar).
  MajorSpeciesEnvironment on = Env();
  on.enforce_n2 = true;
  tiegcm::AdvanceMajorSpecies(on, *fs_, scratch_.get(), *work_, state_.get());
  const std::vector<double> plain = Snapshot();
  ASSERT_EQ(off.size(), plain.size());
  for (std::size_t n = 0; n < off.size(); ++n) {
    EXPECT_DOUBLE_EQ(plain[n], off[n]) << "第 " << n << " 个值变了";
  }
}

TEST_F(MajorSpeciesTest, EnforceN2SwitchChangesOutputWhenTriggered) {
  // Boost upper-half O2 production to force upper-level n2<0.01 and trigger
  // the enforce branch (lower half stays near n2~0.7 so ktop lands in the
  // middle; triggering the whole column would hit the ktop==lev0 guard).
  FillQuietBase();
  const int kmid = (lev0_ + lev1_) / 2;
  for (int lat = lat0_; lat <= lat1_; ++lat) {
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = kmid; k <= lev1_ - 1; ++k) {
        fs_->at(1, k, i, 0, lat) = 5.0;
      }
    }
  }
  MajorSpeciesEnvironment off = Env();
  off.enforce_n2 = false;
  tiegcm::AdvanceMajorSpecies(off, *fs_, scratch_.get(), *work_,
                              state_.get());
  const std::vector<double> plain = Snapshot();
  FillQuietBase();
  for (int lat = lat0_; lat <= lat1_; ++lat) {
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = kmid; k <= lev1_ - 1; ++k) {
        fs_->at(1, k, i, 0, lat) = 5.0;
      }
    }
  }
  MajorSpeciesEnvironment on = Env();
  on.enforce_n2 = true;
  tiegcm::AdvanceMajorSpecies(on, *fs_, scratch_.get(), *work_, state_.get());
  const std::vector<double> enforced = Snapshot();
  ASSERT_EQ(plain.size(), enforced.size());
bool changed = false;
  for (std::size_t n = 0; n < plain.size(); ++n) {
    if (plain[n] != enforced[n]) {
      changed = true;
      break;
    }
  }
  EXPECT_TRUE(changed) << "enforce 开了输出却逐位不动：分支没跑起来";
  // Control: when off, zeroing xnmbar must not move output (the solver does not
  // read it here; if output changed, the solver would also be consuming xnmbar
  // and the attribution below would be tainted).
  FillQuietBase();
  for (int t = 0; t < 2; ++t) {
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        for (int k = lev0_; k <= lev1_; ++k) {
          state_->xnmbar(k, i, j, t) = 0.0;
        }
      }
    }
  }
  for (int lat = lat0_; lat <= lat1_; ++lat) {
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = kmid; k <= lev1_ - 1; ++k) {
        fs_->at(1, k, i, 0, lat) = 5.0;
      }
    }
  }
  MajorSpeciesEnvironment off_zero = Env();
  off_zero.enforce_n2 = false;
  tiegcm::AdvanceMajorSpecies(off_zero, *fs_, scratch_.get(), *work_,
                              state_.get());
  const std::vector<double> offzero = Snapshot();
  ASSERT_EQ(plain.size(), offzero.size());
  for (std::size_t n = 0; n < plain.size(); ++n) {
    EXPECT_DOUBLE_EQ(offzero[n], plain[n])
        << "第 " << n << " 个值变了：solver 本身读 xnmbar，下面的归因不干净";
  }
  // When on, zeroing xnmbar must move output (enforce reads it: log(0) yields
  // NaN). Uniform scaling is invisible due to absorption and cancellation
  // identities, whereas zeroing is guaranteed visible; the control above proved
  // the solver ignores xnmbar, so the difference can only come from enforce.
  FillQuietBase();
  for (int t = 0; t < 2; ++t) {
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        for (int k = lev0_; k <= lev1_; ++k) {
          state_->xnmbar(k, i, j, t) = 0.0;
        }
      }
    }
  }
  for (int lat = lat0_; lat <= lat1_; ++lat) {
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = kmid; k <= lev1_ - 1; ++k) {
        fs_->at(1, k, i, 0, lat) = 5.0;
      }
    }
  }
  tiegcm::AdvanceMajorSpecies(on, *fs_, scratch_.get(), *work_, state_.get());
  const std::vector<double> scaled = Snapshot();
  ASSERT_EQ(enforced.size(), scaled.size());
  changed = false;
  for (std::size_t n = 0; n < enforced.size(); ++n) {
    if (enforced[n] != scaled[n]) {
      changed = true;
      break;
    }
  }
  EXPECT_TRUE(changed) << "enforce 开着但 xnmbar 缩放没动输出：没读到 xnmbar";
}

}  // namespace
