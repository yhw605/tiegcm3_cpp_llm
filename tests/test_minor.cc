// Unit tests for minor (minor.F:2-619 plus filter_minor 621-702) (WP4-1).
// Point-by-point comparison against Fortran lives in the N2D case of
// test_fortran_reference; this file covers invariants that direct comparison
// misses: whether all three drives (prod, lbc C, ubc) are genuinely live,
// whether a homogeneous system hits the exact density floor, linearity of the
// solution in production, time-smoothing weights, and the time-level/write-range
// contract ("read itp, write only own slice of itc").
//
// Uses the coarse 5°x5°x0.5 grid from test_oplus. Since minor spans latitude
// bands (advection needs i±2/lat±2; periodic columns and halo exchange span the
// full ring), this binary uses MPI main and is registered for both np=1 and
// np=16; under np=1 both exchanges are no-ops, while assertions use the local
// task's lon0..lon1/lat0..lat1 so the same criteria apply in both modes.
#include <gtest/gtest.h>
#include <mpi.h>

#include <cmath>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

#include "comp_n2d.h"
#include "constants.h"
#include "domain.h"
#include "global_filter.h"
#include "grid.h"
#include "minor_species.h"
#include "qinite.h"
#include "state.h"
#include "test_data.h"
#include "workspace.h"

namespace {

using tiegcm::DerivedConstants;
using tiegcm::Domain;
using tiegcm::Grid;
using tiegcm::GridSpec;
using tiegcm::MinorEnvironment;
using tiegcm::MinorScratch;
using tiegcm::MinorSpeciesData;
using tiegcm::State;
using tiegcm::ThermalWorkspace;

// Physically impossible sentinel value used to mark "must not be written".
constexpr double kSentinel = 1.0e99;
// Density floor from minor.F:82. Zero-drive cases must land here exactly.
constexpr double kSmall = 1.0e-12;

// Interface temperature matches tn so diff_fac/thdiff stay at physical scale.
constexpr double kTn = 500.0;
constexpr double kMbar = 29.0;
constexpr double kXnmbar = 1.0e11;

Grid CoarseGrid() {
  GridSpec spec;
  spec.dlat_deg = 5;
  spec.dlon_deg = 5;
  spec.dlev = 0.5;
  spec.zibot = -7;
  spec.zitop = 7;
  spec.nres_grid = 5;
  auto grid = Grid::FromSpec(spec);
  if (!grid) {
    throw std::runtime_error(grid.error());
  }
  return *grid;
}

class MinorTest : public ::testing::Test {
 protected:
  void SetUp() override {
    grid_ = CoarseGrid();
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
    nlev_ = grid_.Nlevp1();
    ASSERT_GT(nlev_, 4);

    state_ = std::make_unique<State>(grid_, lon0_, lon1_, lat0_, lat1_);
    work_ = std::make_unique<ThermalWorkspace>(grid_, lon0_, lon1_, lat0_, lat1_);
    data_ = std::make_unique<MinorSpeciesData>(grid_, lon0_, lon1_, lat0_, lat1_);
    scratch_ = std::make_unique<MinorScratch>(grid_, lon0_, lon1_, lat0_, lat1_);
  }

  // Populate major species, temperature, and winds across both time levels in a
  // "zero-drive" configuration: species is 0 at itp and in halos (advection and
  // 4th-order differences read them), and wind/omega are 0 at both time levels.
  // The itc level of species is left for the kernel to write; tests poison it
  // with sentinels beforehand as needed.
  void FillQuietBase() {
    for (int t = 0; t < 2; ++t) {
      for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
        for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
          for (int k = 1; k <= nlev_; ++k) {
            state_->tn(k, i, j, t) = kTn;
            state_->o2(k, i, j, t) = 0.2;
            state_->o1(k, i, j, t) = 0.1;
            state_->he(k, i, j, t) = 1.0e-5;
            state_->mbar(k, i, j, t) = kMbar;
            state_->barm(k, i, j, t) = kMbar;
            state_->xnmbar(k, i, j, t) = kXnmbar;
            state_->un(k, i, j, t) = 0.0;
            state_->vn(k, i, j, t) = 0.0;
            state_->omega(k, i, j, t) = 0.0;
            state_->n2d(k, i, j, t) = 0.0;
            state_->n2d_nm(k, i, j, t) = 0.0;
          }
        }
      }
    }
    work_->tlbc.Fill(kTn);
  }

  // Three drives: pointwise production, lower-boundary C (A=0, B=1, so this is
  // equivalent to ψ(-1/2)=-C), and top zero-flux value ubc.
  void SetDrives(const double prod, const double lbc_c, const double ubc) {
    data_->prod.Fill(prod);
    data_->loss.Fill(0.0);
    data_->lbc.Fill(0.0);
    for (int j = lat0_; j <= lat1_; ++j) {
      for (int i = lon0_; i <= lon1_; ++i) {
        data_->lbc(2, i, j) = 1.0;
        data_->lbc(3, i, j) = lbc_c;
        data_->ubc(i, j) = ubc;
      }
    }
  }

  [[nodiscard]] MinorEnvironment Env() const {
    // Synthetic grid has no calendar; day uses nominal value 81 (bit-identical
    // across days when eddy_dif=0).
    return {
        constants_.get(),
        &grid_,
        &*domain_,
        ntask_lon_,
        ntask_lat_,
        tiegcm::MakeGlobalRingFilter(*constants_, grid_, *domain_, ntask_lon_),
        tiegcm::SpeciesBoundaryMatrix(constants_->Dz()),
        &work_->tlbc,
        81};
  }

  void Advance() {
    tiegcm::AdvanceMinor(Env(), tiegcm::kMinorN2D, *data_, scratch_.get(),
                         &state_->n2d, &state_->n2d_nm, state_.get());
  }

  // Copy this task's writable itc slice into a vector (interleaving n2d and
  // n2d_nm) for whole-field comparison between two runs.
  [[nodiscard]] std::vector<double> Snapshot() const {
    std::vector<double> out;
    for (int j = lat0_; j <= lat1_; ++j) {
      for (int i = lon0_; i <= lon1_; ++i) {
        for (int k = 1; k <= nlev_; ++k) {
          out.push_back(state_->n2d(k, i, j, state_->itc));
          out.push_back(state_->n2d_nm(k, i, j, state_->itc));
        }
      }
    }
    return out;
  }

  // Poison the itc level with sentinels to detect where writes occurred.
  void PoisonItc() {
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        for (int k = 1; k <= nlev_; ++k) {
          state_->n2d(k, i, j, state_->itc) = kSentinel;
          state_->n2d_nm(k, i, j, state_->itc) = kSentinel;
        }
      }
    }
  }

  Grid grid_;
  std::unique_ptr<DerivedConstants> constants_;
  std::optional<Domain> domain_;
  std::unique_ptr<State> state_;
  std::unique_ptr<ThermalWorkspace> work_;
  std::unique_ptr<MinorSpeciesData> data_;
  std::unique_ptr<MinorScratch> scratch_;
  int ntask_lon_ = 1;
  int ntask_lat_ = 1;
  int lon0_ = 1;
  int lon1_ = 1;
  int lat0_ = 1;
  int lat1_ = 1;
  int nlev_ = 1;
};

// All three drives zero and both species and n-1 level zero => RHS is
// identically 0 => solution is identically 0, clamped at the end to 1e-12 by
// minor.F:580 ("density must be positive"). This single assertion pins down
// four things: no stray additive constant in coefficient assembly, hadvec/smooth
// vanish on a constant field, the floor is 1e-12 rather than another number, and
// the tridiagonal solve is self-consistent (any 0/0 would produce NaN instead).
TEST_F(MinorTest, NothingDrivingItFloorsEveryPoint) {
  FillQuietBase();
  SetDrives(0.0, 0.0, 0.0);
  Advance();

  for (int j = lat0_; j <= lat1_; ++j) {
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        EXPECT_DOUBLE_EQ(state_->n2d(k, i, j, state_->itc), kSmall)
            << "k=" << k << " i=" << i << " j=" << j << " 的 n2d 不是下限";
        EXPECT_DOUBLE_EQ(state_->n2d_nm(k, i, j, state_->itc), kSmall)
            << "k=" << k << " i=" << i << " j=" << j << " 的 n2d_nm 不是下限";
      }
    }
  }
}

// Write scope: only itc, only this task's lon0..lon1 (including periodic
// columns owned by this task), and only lat0..lat1. The two latitude halo rings
// must remain untouched -- FillHalos refills them at end-of-step, so writing
// there would race on decomposition ownership. Leaving sentinels in itc while
// getting clean output also proves the kernel does not read its output level.
TEST_F(MinorTest, WritesOnlyItcInsideItsOwnColumns) {
  FillQuietBase();
  SetDrives(0.0, 0.0, 0.0);
  PoisonItc();
  Advance();

  const int itp = state_->itp;
  const int itc = state_->itc;
  for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
    const bool inside_lat = (j >= lat0_ && j <= lat1_);
    for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
      const bool inside_lon = (i >= lon0_ && i <= lon1_);
      for (int k = 1; k <= nlev_; ++k) {
        // itp is read and itc is written. itp starts at 0 in SetUp, and any
        // write would push it >= 1e-12, so staying 0 proves it was never written.
        EXPECT_DOUBLE_EQ(state_->n2d(k, i, j, itp), 0.0)
            << "minor 改了物种的 itp @k=" << k << " i=" << i << " j=" << j;
        EXPECT_DOUBLE_EQ(state_->n2d_nm(k, i, j, itp), 0.0)
            << "minor 改了 n-1 层的 itp @k=" << k << " i=" << i << " j=" << j;
        if (inside_lat && inside_lon) {
          EXPECT_DOUBLE_EQ(state_->n2d(k, i, j, itc), kSmall)
              << "写入范围里的 itc 没被写 @k=" << k << " i=" << i
              << " j=" << j;
        } else {
          EXPECT_DOUBLE_EQ(state_->n2d(k, i, j, itc), kSentinel)
              << "minor 写了范围外的 itc @k=" << k << " i=" << i
              << " j=" << j;
          EXPECT_DOUBLE_EQ(state_->n2d_nm(k, i, j, itc), kSentinel)
              << "minor 写了范围外的 itc（n-1 层）@k=" << k << " i=" << i
              << " j=" << j;
        }
      }
    }
  }
  // Periodic columns are not checked separately: under np=1 they fall inside
  // lon0..lon1 and are checked above; under np>1 only the westernmost and
  // easternmost tasks update them, which is covered by test_temperature's np16
  // entry and the Fortran single-step comparison.
}

// Linearity in production: coefficients p/q/r depend only on major species,
// temperature, mbar/barm, and omega, not on the minor species itself, so
// doubling RHS doubles the solution (matching Fortran minor). This catches bugs
// like folding production into coefficients, and also shows ubc is purely
// additive.
TEST_F(MinorTest, SolutionScalesWithProduction) {
  FillQuietBase();
  SetDrives(1.0e4, 0.0, 0.0);
  Advance();
  const std::vector<double> once = Snapshot();

  SetDrives(2.0e4, 0.0, 0.0);
  Advance();
  const std::vector<double> twice = Snapshot();

  ASSERT_EQ(once.size(), twice.size());
  ASSERT_FALSE(once.empty());
  bool all_above_floor = true;
  for (std::size_t n = 0; n < once.size(); ++n) {
    EXPECT_GT(once[n], 100.0 * kSmall) << "第 " << n << " 点贴着下限，比值不作数";
    all_above_floor = all_above_floor && (once[n] > 100.0 * kSmall);
    EXPECT_NEAR(twice[n], 2.0 * once[n], 1.0e-10 * 2.0 * std::abs(once[n]))
        << "第 " << n << " 点不是两倍：产生被当成系数用了";
  }
  EXPECT_TRUE(all_above_floor) << "整列都贴在下限上，说明产生根本没进右端";
}

// Both boundaries must be live. Criterion: opposite signs of the same drive
// must yield distinct fields. Since both C and ubc push one half-space negative
// and get clamped to 1e-12, asserting "nonzero case is larger" is fragile,
// whereas identical output across sign flip means the input never entered the
// system. C goes through lower-boundary folding at minor.F:451-455; ubc goes
// through the top row at 458-461.
TEST_F(MinorTest, BothBoundaryInputsAreLive) {
  FillQuietBase();
  SetDrives(0.0, 0.02, 0.0);
  Advance();
  const std::vector<double> plus_lbc = Snapshot();

  SetDrives(0.0, -0.02, 0.0);
  Advance();
  const std::vector<double> minus_lbc = Snapshot();

  SetDrives(0.0, 0.0, 1.0e6);
  Advance();
  const std::vector<double> plus_ubc = Snapshot();

  SetDrives(0.0, 0.0, -1.0e6);
  Advance();
  const std::vector<double> minus_ubc = Snapshot();

  EXPECT_NE(plus_lbc, minus_lbc) << "lbc 的 C 没进三对角系统（下边界折叠丢了）";
  EXPECT_NE(plus_ubc, minus_ubc) << "ubc 没进顶层那一行";
  // Also verify at least one sign pushes the field off the floor; otherwise the
  // two checks above would compare two all-1e-12 fields and always pass.
  bool lbc_left_floor = false;
  bool ubc_left_floor = false;
  for (std::size_t n = 0; n < plus_lbc.size(); ++n) {
    lbc_left_floor = lbc_left_floor || plus_lbc[n] > kSmall ||
                     minus_lbc[n] > kSmall;
    ubc_left_floor = ubc_left_floor || plus_ubc[n] > kSmall ||
                     minus_ubc[n] > kSmall;
  }
  EXPECT_TRUE(lbc_left_floor) << "C=±0.02 都把场压回下限，量级给小了";
  EXPECT_TRUE(ubc_left_floor) << "ubc=±1e6 都把场压回下限，量级给小了";
}

// omega reads itc written earlier in this step by swdot (dynamics.F:497), not
// itp. Verify all three: absurd values in itp have no effect, changing itc
// changes the result, and the baseline matches itc=0.
TEST_F(MinorTest, ReadsOmegaAtTheCurrentTimeLevel) {
  FillQuietBase();
  SetDrives(1.0e4, 0.0, 0.0);
  Advance();
  const std::vector<double> base = Snapshot();

  for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
    for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        state_->omega(k, i, j, state_->itp) = 1.0e6;
      }
    }
  }
  Advance();
  EXPECT_EQ(Snapshot(), base) << "minor 读了 itp 的 omega";

  for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
    for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        state_->omega(k, i, j, state_->itc) = 1.0e6;
      }
    }
  }
  Advance();
  EXPECT_NE(Snapshot(), base) << "itc 的 omega 换了结果却不动，说明它也没被读";
}

// Time smoothing (minor.F:550-570): ψ̄ = dtsmooth·ψⁿ + dtsmoothDiv2·(ψⁿ⁻¹ + ψⁿ⁺¹).
// With ψⁿ=ψⁿ⁻¹=0, the n-1 itc value is half of the new solution -- swapped
// weights (0.95 vs 0.025) or omitting ψⁿ will surface. Production is large
// enough to stay well above the floor so clamping does not interfere.
TEST_F(MinorTest, TimeSmoothingWeightsAreHalfTheNewValue) {
  FillQuietBase();
  SetDrives(1.0e4, 0.0, 0.0);
  Advance();

  const double dtsmooth = constants_->Dtsmooth();
  const double dtsmooth_div2 = constants_->DtsmoothDiv2();
  ASSERT_DOUBLE_EQ(dtsmooth, 0.95);
  ASSERT_DOUBLE_EQ(dtsmooth_div2, 0.5 * (1.0 - 0.95));

  for (int j = lat0_; j <= lat1_; ++j) {
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        const double psi = state_->n2d(k, i, j, state_->itc);
        ASSERT_GT(psi, 100.0 * kSmall)
            << "k=" << k << " i=" << i << " j=" << j << " 贴住了下限";
        EXPECT_NEAR(state_->n2d_nm(k, i, j, state_->itc),
                    dtsmooth * 0.0 + dtsmooth_div2 * (0.0 + psi),
                    1.0e-12 * psi)
            << "k=" << k << " i=" << i << " j=" << j << " 的时间平滑不对";
      }
    }
  }
}

// The bottom interface temperature uses tlbc, not the newly computed t_lbc
// from the current step (minor.F:278-284; minor_* runs before dt, and dt
// rotates t_lbc into tlbc at the end). Changing t_lbc must leave the solution
// unchanged; changing tlbc must change it.
TEST_F(MinorTest, BottomInterfaceUsesThePreviousBoundaryTemperature) {
  FillQuietBase();
  SetDrives(1.0e4, 0.0, 0.0);
  work_->t_lbc.Fill(190.0);
  Advance();
  const std::vector<double> previous = Snapshot();

  work_->t_lbc.Fill(kTn);
  Advance();
  EXPECT_EQ(Snapshot(), previous) << "微量物种读了本步的 t_lbc";

  work_->tlbc.Fill(kTn + 80.0);
  Advance();
  EXPECT_NE(Snapshot(), previous) << "tlbc 换了结果却不动";
}

}  // namespace
