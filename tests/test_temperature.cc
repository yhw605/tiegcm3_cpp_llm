// Neutral temperature tests: hand-crafted tridiagonal column (checked against
// an independent Thomas solve), hand-crafted Joule heating column, two-time-level
// advecv hand-crafted column, and a full source-file step.
// The source-file step depends on config.json and source history (skipped if
// missing); it runs at any rank count, with np=1 writing global reduction
// references for np>1 to compare against. The same step also verifies that the
// AdvanceDynamics orchestrator is bitwise identical to calling the temperature
// and wind steps directly.
#include <gtest/gtest.h>
#include <mpi.h>
#include <netcdf.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "advec.h"
#include "comp_ar.h"
#include "comp_n2d.h"
#include "comp_n4s.h"
#include "comp_no.h"
#include "comp_o2o.h"
#include "constants.h"
#include "diag_halo.h"
#include "dynamics_step.h"
#include "elden.h"
#include "field.h"
#include "global_filter.h"
#include "grid.h"
#include "halo.h"
#include "input.h"
#include "ion_drag.h"
#include "mag_setup.h"
#include "major_species.h"
#include "neutral_step.h"
#include "qjion.h"
#include "qjnno.h"
#include "qjoule.h"
#include "settei.h"
#include "source.h"
#include "state.h"
#include "temperature.h"
#include "temperature_step.h"
#include "test_data.h"
#include "tridiagonal.h"
#include "wind.h"
#include "workspace.h"

namespace {

using tiegcm::testing::ConfigAvailable;
using tiegcm::testing::ConfigPath;
using tiegcm::testing::Decompose;
using tiegcm::testing::InputReady;
using tiegcm::testing::LoadTestInput;
using tiegcm::testing::NetcdfFile;
using tiegcm::testing::ReadDoubleVariable;
using tiegcm::testing::ScratchDir;

// Absolute gates for np=1. The reference file in scratch is overwritten by
// np=1 on every run, so it only catches parallel-inconsistency bugs and cannot
// detect physics drift (e.g., a missing heating term or a changed w source):
// after WP2 wired `filter_tn` into dt and switched dt/duv's w to swdot, the
// global TN sum changed from 327424825.209892 to the value below while ctest
// still passed.
// These five constants are an **intentional** baseline from 2026-10-15 (after
// WP3-4b). Updating them must be explicit and recorded in doc 20's delivery
// log. WP3-4b wired qjion/qjoule_ti/settei into the dynamics step, changing the
// four wind values (UN/VN sums and longitude-weighted sums) again: qjion
// (qjion.F:125/132/133) **accumulates** ion chemical heating qphoto+qic into
// work->qtotal, and dt consumes that accumulated qtotal (temperature.cc:130),
// so TN at itc now includes ion heating for the first time — max relative TN
// diff in single-step parity dropped from 2.980e-3 (k=56,i=52,j=2) to
// 9.108e-4 (k=40,i=61,j=70), and the peak location shifted. duv's
// PressureGradient reads TN at itc (tn_upd in wind.cc:103), so wind moved with
// TN: UN 118138015.45295483 -> 118137923.45112231 (-7.8e-7), VN
// 54869420.950145222 -> 54869337.674827419 (-1.5e-6), weighted sums
// -42957702965.744164 -> -42958137178.437721 and 3248558592.3017263 ->
// 3248555593.3120842. Earlier, WP3-4a wired oplus into the dynamics step and
// also shifted these four values: oplus field-aligned drag fe/fn (the other
// two terms in duv.F:168-175) changed from nullptr to real values; WP3-3 had
// elden add the three minor ions for lamdas and actually read the six lower
// boundary fields from the source history (previously tlbc/ulbc/vlbc/*_nm were
// 0, making the lowest interface temperature in duv.F:231 always 0).
//
// Both OMEGA values (abs sum and weighted sum) stayed bit-identical across
// WP3-3/4a/4b: swdot finishes in Prepare before qjion and omega does not read
// TN at itc, so none of those upstream changes reach it. Both TN/HDT values
// also stayed unchanged, for a different reason: their gate lives in
// AdvancesOneStepWithPhysicalRanges, which calls AdvanceNeutralTemperature
// (Prepare+dt only, **without** qjion) to fingerprint the "pure temperature
// step"; TN with ion heating only appears in DynamicsEntry's full orchestration
// path, whose gate checks wind rather than the TN sum. qtef from qinite still
// only feeds settei and comp_n2d/comp_n4s, not dt.
// 2026-10-18 4th update: changed advecv's omega from itp back to itc
// (advec.F:134, doc 20 §6.30). dt.F:111 passes TN at itp as the advected
// field, whereas advecv reads vertical velocity w from fields_module at itc;
// C++ previously shared one time level for both. After the fix, single-step
// TN sum and i*TN moved (relative 1.3e-9 / 1.6e-8), while both hdt sums stayed
// bit-identical (hdt assembly does not read omega). Winds changed accordingly
// because PressureGradient reads the new TN(itc); see below for the four old
// wind values.
constexpr double kReferenceTnSum = 327424832.26540929;
constexpr double kReferenceHdtSum = -5743895.4236572273;
// The four wind values below were updated on 2026-10-16 when qjoule_tn
// (dynamics.F:815) was wired into AdvanceDynamics: dt received neutral Joule
// heating for the first time, changing TN(itc), which PressureGradient reads
// (dynamics/wind.cc:103). Before updating, we verified wind parity against
// Fortran did not regress: single-step UN remained 1.484e4 cm/s and VN
// remained 9.931e1, on par with the previous round.
// Later that day, WP4-4 (qjnno + comp_ar/minor_ar) shifted these four values
// a second time. Attributing by disabling both calls in the orchestrated and
// direct paths returned all four sums **bit-for-bit to the previous values**,
// proving the delta came solely from qjnno (which accumulates onto qtotal,
// changing TN(itc) seen by dt), while minor_ar has zero impact on wind within
// one step (argon is neither in mbar/barm nor consumed elsewhere). UN
// 118137911.6204198 -> 118137895.91873662 (rel 1.3e-7), VN
// 54869398.12932194 -> 54869350.94570209 (3.9e-7), i*UN -4.2957967e10 ->
// -4.2958247e10 (6.5e-6), i*VN 3248558527.964548 -> 3248556062.936909 (7.6e-7).
// 2026-10-18 3rd update: after adding glp periodic wrap (duv.F:647-649, doc 20
// §6.28), winds in the first and last four longitude columns switched from
// reading stale periodic columns of tn_upd to the proper interior copies: UN
// 118137895.91873662 -> 118128177.46527261 (8.2e-5), VN
// 54869350.94570209 -> 54869649.24331772 (5.4e-6), i*UN -4.2958247e10 ->
// -4.4259298e10 (3.0%), i*VN 3248556062.936909 -> 3246810194.681637 (5.4e-4).
// Confirmed because direct-vs-orchestrated bitwise checks passed again once
// both shared the same periodic callback, and TN/HDT/OMEGA stayed bit-identical;
// only winds changed, with boundary column weights amplified in the i* sums.
// 2026-10-18 4th update (advecv time-level fix, doc 20 §6.30): UN
// 118128177.46527261 -> 118128177.48566662 (1.7e-10), VN
// 54869649.243317723 -> 54869649.328609854 (1.6e-9), i*UN
// -44259298384.202332 -> -44259298046.935219 (7.6e-9), i*VN
// 3246810194.6816368 -> 3246810198.0099154 (1.0e-9). Both |OMEGA| values
// stayed bit-identical: swdot finishes before dt, independent of TN's level.
constexpr double kReferenceUnSum = 118128177.48566662;
constexpr double kReferenceVnSum = 54869649.328609854;
constexpr double kReferenceOmegaAbsSum = 4.9252722381161558;
// Five longitude-weighted baselines (the two wind entries updated 2026-10-16
// with qjoule_tn). These are the fingerprints that catch the ring filter:
// replacing dt's tn_filter with a no-op leaves the plain sums above
// bit-identical (ring filtering preserves the zonal mean), whereas i*TN jumps.
// i*UN and i*VN were updated as above with WP4-4; TN/HDT/OMEGA stayed identical.
// 2026-10-18 4th update (same advecv time-level fix): i*TN
// 24151309724.708023 -> 24151309339.006485 (1.6e-8); i*hdt and i*|OMEGA|
// unchanged; see the wind block above for old i*UN/i*VN values.
constexpr double kReferenceTnWeightedSum = 24151309339.006485;
constexpr double kReferenceHdtWeightedSum = -967633809.66068959;
constexpr double kReferenceUnWeightedSum = -44259298046.935219;
constexpr double kReferenceVnWeightedSum = 3246810198.0099154;
constexpr double kReferenceOmegaAbsWeightedSum = 357.05080284184027;

// 1e-12 relative bound: summation order under np=1 is deterministic so reruns
// are bit-identical, whereas any real physical change is >= 1e-8 (WP2 was 2e-8),
// giving four orders of magnitude of margin.
void ExpectMatchesAbsoluteBaseline(double value, double reference,
                                   const char* name) {
  const double scale = std::abs(reference) > 1.0 ? std::abs(reference) : 1.0;
  EXPECT_NEAR(value, reference, 1.0e-12 * scale)
      << name
      << " 的全局和与基线不符：这一步改了物理，或者改了指数的来源。"
         "若确实是故意的，重新基线并写进 20 号文档";
}

int Slot(int k, int i, int lev0, int nlev, int lon0) {
  return (k - lev0) + nlev * (i - lon0);
}

// Full-block bitwise comparison including halos. NaN != NaN, so this also catches NaNs.
void ExpectBitwiseEqual(const char* name, const tiegcm::Field<3>& reference,
                        const tiegcm::Field<3>& actual) {
  ASSERT_EQ(reference.Origin(), actual.Origin()) << name << " 原点不同";
  ASSERT_EQ(reference.Extent(), actual.Extent()) << name << " 范围不同";
  const std::array<int, 3> first = reference.Origin();
  const std::array<std::size_t, 3> extent = reference.Extent();
  for (std::size_t j = 0; j < extent[2]; ++j) {
    for (std::size_t i = 0; i < extent[1]; ++i) {
      for (std::size_t k = 0; k < extent[0]; ++k) {
        const int kk = first[0] + static_cast<int>(k);
        const int ii = first[1] + static_cast<int>(i);
        const int jj = first[2] + static_cast<int>(j);
        ASSERT_EQ(reference(kk, ii, jj), actual(kk, ii, jj))
            << name << " 在 (k,i,j)=(" << kk << ',' << ii << ',' << jj
            << ") 不逐位一致";
      }
    }
  }
}

void ExpectBitwiseEqual(const char* name, const tiegcm::Field<4>& reference,
                        const tiegcm::Field<4>& actual) {
  ASSERT_EQ(reference.Origin(), actual.Origin()) << name << " 原点不同";
  ASSERT_EQ(reference.Extent(), actual.Extent()) << name << " 范围不同";
  const std::array<int, 4> first = reference.Origin();
  const std::array<std::size_t, 4> extent = reference.Extent();
  for (std::size_t t = 0; t < extent[3]; ++t) {
    for (std::size_t j = 0; j < extent[2]; ++j) {
      for (std::size_t i = 0; i < extent[1]; ++i) {
        for (std::size_t k = 0; k < extent[0]; ++k) {
          const int kk = first[0] + static_cast<int>(k);
          const int ii = first[1] + static_cast<int>(i);
          const int jj = first[2] + static_cast<int>(j);
          const int tt = first[3] + static_cast<int>(t);
          ASSERT_EQ(reference(kk, ii, jj, tt), actual(kk, ii, jj, tt))
              << name << " 在 (k,i,j,t)=(" << kk << ',' << ii << ',' << jj
              << ',' << tt << ") 不逐位相同";
        }
      }
    }
  }
}

// Hand-crafted 5-level column: both SolveTridiagonal and independent Thomas back-substitution should recover the known temperatures.
TEST(NeutralConduction, SolvesHandColumnAndMatchesIndependentThomas) {
  constexpr int kLev0 = 1;
  constexpr int kLev1 = 6;
  constexpr int kLon = 3;
  constexpr int kNlev = 6;
  const double truth[] = {0, 200, 210, 230, 260, 300};
  std::vector<double> a(kNlev), b(kNlev), c(kNlev), f(kNlev), solved(kNlev);
  for (int k = 1; k <= 4; ++k) {
    const int slot = Slot(k, kLon, kLev0, kNlev, kLon);
    a[slot] = k == 1 ? 0.0 : 2.0;
    b[slot] = k == 1 ? -6.0 : -4.0;
    c[slot] = 2.0;
  }
  const int top = Slot(5, kLon, kLev0, kNlev, kLon);
  a[top] = 2;
  b[top] = -2;
  c[top] = 0;
  for (int k = 1; k <= 5; ++k) {
    const int slot = Slot(k, kLon, kLev0, kNlev, kLon);
    double value = b[slot] * truth[k];
    if (k > 1) value += a[slot] * truth[k - 1];
    if (k < 5) value += c[slot] * truth[k + 1];
    f[slot] = value;
  }

  std::vector<double> independent(5);
  {
    std::vector<double> cprime(5), dprime(5);
    cprime[0] = c[0] / b[0];
    dprime[0] = f[0] / b[0];
    for (int k = 1; k < 5; ++k) {
      const double denom = b[k] - a[k] * cprime[k - 1];
      cprime[k] = c[k] / denom;
      dprime[k] = (f[k] - a[k] * dprime[k - 1]) / denom;
    }
    independent[4] = dprime[4];
    for (int k = 3; k >= 0; --k) {
      independent[k] = dprime[k] - cprime[k] * independent[k + 1];
    }
  }

  tiegcm::SolveTridiagonal(a, b, c, f, solved, kLev0, kLev1, kLev0, 5, kLon,
                           kLon, 10);
  for (int k = 1; k <= 5; ++k) {
    EXPECT_NEAR(solved[k - 1], truth[k], 1.0e-8)
        << "SolveTridiagonal 在 k=" << k << " 与已知温度不一致";
    EXPECT_NEAR(independent[k - 1], truth[k], 1.0e-8)
        << "独立 Thomas 回代在 k=" << k << " 与已知温度不一致";
  }
}

// Hand-crafted Joule heating column: interior levels should be 1.5, top level untouched.
TEST(NeutralJoule, HandColumnHeatingIsExpected) {
  constexpr int kLev0 = 1;
  constexpr int kLev1 = 3;
  const std::array<int, 3> first = {kLev0, 1, 1};
  const std::array<int, 3> last = {kLev1, 1, 1};
  tiegcm::Field<3> un(first, last), vn(first, last), omega(first, last);
  tiegcm::Field<3> ui(first, last), vi(first, last), wi(first, last);
  tiegcm::Field<3> lam1(first, last), scht(first, last), qji(first, last);
  for (int k = kLev0; k <= kLev1; ++k) {
    ui(k, 1, 1) = 100.0;
    lam1(k, 1, 1) = 1.0e-4;
    scht(k, 1, 1) = 1.0e6;
  }
  tiegcm::JouleHeating(un, vn, omega, ui, vi, wi, lam1, scht, kLev0, kLev1, 1,
                       1, 1, 1.5, &qji);

  const double expected = 1.5;
  for (int k = kLev0; k <= kLev1 - 1; ++k) {
    EXPECT_NEAR(qji(k, 1, 1), expected, 1.0e-12)
        << "焦耳加热手造气柱不是 1.5 @k=" << k;
  }
  EXPECT_DOUBLE_EQ(qji(kLev1, 1, 1), 0.0) << "焦耳加热不该写顶层";
}

// advecv's two inputs come from different time levels: dt.F:111 passes the
// advected temperature tn(:,:,lat,itp), while advecv.F:134/156/166 reads
// vertical velocity w(...,itc) from fields_module — just written by swdot in
// this step. Sharing one time_level causes polar winds from step 2 onward to
// diverge from Fortran starting at this step (doc 20 §6.30). Construct four
// distinct tn/omega time-level fields, recompute advecv term by term, and verify
// both wrong-time-level candidates produce different numbers.
TEST(NeutralVerticalAdvection, SplitsAdvectedAndOmegaTimeLevels) {
  tiegcm::GridSpec spec;
  spec.dlat_deg = 5;
  spec.dlon_deg = 5;
  spec.dlev = 0.5;
  spec.zibot = -7;
  spec.zitop = 7;
  spec.nres_grid = 5;
  auto made = tiegcm::Grid::FromSpec(spec);
  ASSERT_TRUE(made.has_value()) << made.error();
  const tiegcm::Grid& grid = *made;
  const tiegcm::DerivedConstants constants(grid, 60, 0);

  // dt.F's two time levels: advected TN at itp, omega at itc. Indices
  // intentionally match State::itp/itc defaults so swapped arguments cannot
  // pass by coincidence.
  constexpr int kAdvected = 0;
  constexpr int kOmega = 1;
  const int lev0 = 1;
  const int lev1 = grid.Nlevp1();
  const int nlev = lev1 - lev0 + 1;
  const int lon0 = 3;
  const int lon1 = grid.Nlon() + 2;
  const int lon_max = grid.Nlonp4();
  const int nlon = lon1 - lon0 + 1;
  const int lat = grid.Nlat() / 2;

  // Vertical gradients deliberately differ between time levels: a constant
  // offset alone would cancel out in interior differences for "using tn(itc)",
  // rendering that probe useless.
  auto temperature = [](int k, int i, int level) {
    return (level == kAdvected ? 200.0 + 3.0 * k : 400.0 + 5.0 * k) + 0.02 * i;
  };
  auto vertical_velocity = [](int k, int i, int level) {
    return (level == kAdvected ? 1.0e-3 : -4.0e-3) *
           (1.5 + 0.25 * k + 1.0e-3 * i);
  };
  auto lower_boundary = [](int i) { return 170.0 + 0.5 * i; };

  tiegcm::State state(grid);
  for (int i = lon0; i <= lon1; ++i) {
    for (int k = lev0; k <= lev1 - 1; ++k) {
      for (const int level : {kAdvected, kOmega}) {
        state.tn(k, i, lat, level) = temperature(k, i, level);
        state.omega(k, i, lat, level) = vertical_velocity(k, i, level);
      }
    }
  }
  std::vector<double> boundary(static_cast<std::size_t>(nlon));
  for (int i = lon0; i <= lon1; ++i) {
    boundary[static_cast<std::size_t>(i - lon0)] = lower_boundary(i);
  }

  // Recompute parameterized by advected and omega levels to evaluate both wrong candidates.
  auto advecv = [&](int advected_level, int omega_level, double* out) {
    const double dsig = 0.5 / constants.Dz();
    for (int i = lon0; i <= lon1; ++i) {
      std::vector<double> column(static_cast<std::size_t>(nlev), 0.0);
      column[0] = (temperature(lev0, i, advected_level) - lower_boundary(i)) *
                  vertical_velocity(lev0, i, omega_level) * 2.0;
      for (int k = lev0 + 1; k <= lev1 - 1; ++k) {
        column[static_cast<std::size_t>(k - lev0)] =
            (temperature(k, i, advected_level) -
             temperature(k - 1, i, advected_level)) *
            vertical_velocity(k, i, omega_level);
      }
      for (int k = lev0; k <= lev1 - 1; ++k) {
        out[Slot(k, i, lev0, nlev, lon0)] =
            (column[static_cast<std::size_t>(k - lev0)] +
             column[static_cast<std::size_t>(k + 1 - lev0)]) *
            dsig;
      }
    }
  };

  std::vector<double> expected(static_cast<std::size_t>(nlev * nlon), 0.0);
  std::vector<double> wrong_omega(static_cast<std::size_t>(nlev * nlon), 0.0);
  std::vector<double> wrong_advected(static_cast<std::size_t>(nlev * nlon),
                                     0.0);
  advecv(kAdvected, kOmega, expected.data());
  advecv(kAdvected, kAdvected, wrong_omega.data());
  advecv(kOmega, kOmega, wrong_advected.data());

  constexpr double kPoison = -7.777e11;
  std::vector<double> actual(static_cast<std::size_t>(nlev * nlon), kPoison);
  tiegcm::VerticalAdvection(constants, state, kAdvected, kOmega, lev0, lev1,
                            lon0, lon1, lon_max, lat, boundary.data(),
                            actual.data());

  int checked = 0;
  int distinguished = 0;
  for (int i = lon0; i <= lon1; ++i) {
    for (int k = lev0; k <= lev1 - 1; ++k) {
      const int slot = Slot(k, i, lev0, nlev, lon0);
      EXPECT_DOUBLE_EQ(actual[static_cast<std::size_t>(slot)],
                       expected[static_cast<std::size_t>(slot)])
          << "advecv 没有按 tn(itp)/omega(itc) 取数 @k=" << k << " i=" << i;
      // Both wrong candidates must actually be distinguishable on this field,
      // otherwise the check above is blind to "omega=itp" or "tn=itc".
      if (actual[static_cast<std::size_t>(slot)] !=
          wrong_omega[static_cast<std::size_t>(slot)]) {
        ++distinguished;
      }
      EXPECT_NE(actual[static_cast<std::size_t>(slot)],
                wrong_omega[static_cast<std::size_t>(slot)])
          << "用 omega(itp) 与正确结果相同，探针失效 @k=" << k << " i=" << i;
      EXPECT_NE(actual[static_cast<std::size_t>(slot)],
                wrong_advected[static_cast<std::size_t>(slot)])
          << "用 tn(itc) 与正确结果相同，探针失效 @k=" << k << " i=" << i;
      ++checked;
    }
  }
  EXPECT_GT(checked, 0);
  EXPECT_GT(distinguished, 0);
  // Top level k=lev1 is not an advecv output and must keep the pre-call poison value.
  for (int i = lon0; i <= lon1; ++i) {
    EXPECT_EQ(actual[static_cast<std::size_t>(Slot(lev1, i, lev0, nlev, lon0))],
              kPoison)
        << "advecv 越界写了顶层 @i=" << i;
  }
}

// Full step from source file: read -> set BCs -> advance -> check physical
// ranges and day/night heating. Runs at any rank count: np=1 writes global
// reductions to a reference file; np>1 compares against it. np=1 and np=16 are
// theoretically bitwise identical (neighbors' interior diffusivity matches this
// rank's overlapping halo), but floating-point summation order differs, so check
// within relative tolerance.
class NeutralSourceStepTest : public ::testing::Test {
 protected:
  void SetUp() override {
    int size = 1;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank_);
    size_ = size;
    if (!ConfigAvailable()) GTEST_SKIP() << "缺少 " << ConfigPath();
    auto loaded = LoadTestInput();
    ASSERT_TRUE(loaded.has_value()) << loaded.error();
    input_ = std::move(*loaded);
    if (!InputReady(input_)) {
      GTEST_SKIP() << "缺少源历史 " << input_.source.file.string();
    }

    auto decomposition = Decompose(size, rank_);
    ASSERT_TRUE(decomposition.has_value())
        << "进程数 " << size << " 拆不成接近正方形的分解";
    ntask_lon_ = decomposition->ntask_lon;
    ntask_lat_ = decomposition->ntask_lat;
    auto domain = tiegcm::Domain::Create(input_.grid, ntask_lon_, ntask_lat_,
                                         decomposition->rank_lon,
                                         decomposition->rank_lat);
    ASSERT_TRUE(domain.has_value()) << domain.error();
    domain_ = *domain;

    state_ = std::make_unique<tiegcm::State>(input_.grid, domain_->Lon0(),
                                             domain_->Lon1(), domain_->Lat0(),
                                             domain_->Lat1());
    work_ = std::make_unique<tiegcm::ThermalWorkspace>(
        input_.grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
        domain_->Lat1());
    auto read = tiegcm::ReadSource(
        input_.source.file, input_.source.start, input_.physics, input_.grid,
        *domain_, state_.get(),
        tiegcm::SourceBoundaries{&work_->tlbc, &work_->ulbc, &work_->vlbc,
                                 &work_->tlbc_nm, &work_->ulbc_nm,
                                 &work_->vlbc_nm});
    ASSERT_TRUE(read.has_value()) << read.error();
    // This fixture does not run tuvz_lbc forcing, so seed the new boundary t_lbc
    // from the source history's tlbc. Note this is only self-consistent for the
    // fixture: on Fortran's first step, t_lbc is interpolated by tuvz_lbc at the
    // current model time and differs from the prior tlbc. Field-by-field parity
    // with Fortran (test_fortran_reference) uses the real ApplyLowerBoundary.
    SeedNewBoundary(work_.get());
  }

  void SeedNewBoundary(tiegcm::ThermalWorkspace* work) {
    for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
      for (int i = domain_->Lon0(); i <= domain_->Lon1(); ++i) {
        work->t_lbc(i, j) = work->tlbc(i, j);
      }
    }
  }

  int size_ = 1;
  int rank_ = 0;
  int ntask_lon_ = 1;
  int ntask_lat_ = 1;
  tiegcm::Input input_;
  std::optional<tiegcm::Domain> domain_;
  std::unique_ptr<tiegcm::State> state_;
  std::unique_ptr<tiegcm::ThermalWorkspace> work_;
};

// Advance neutral temperature one full step; verify increasing geopotential, mbar/TN/qtotal physical ranges, and residual.
TEST_F(NeutralSourceStepTest, AdvancesOneStepWithPhysicalRanges) {
  const tiegcm::DerivedConstants constants(input_.grid, input_.step_seconds, 0);
  const double seconds = input_.source.start.hour * 3600.0 +
                         input_.source.start.minute * 60.0 +
                         input_.source.start.second;
  auto step = tiegcm::AdvanceNeutralTemperature(
      constants, input_.grid, *domain_, ntask_lon_, ntask_lat_,
      input_.calendar.start_year, input_.source.start.day, seconds,
      input_.forcing.f107, input_.forcing.f107a, state_.get(), work_.get(),
      nullptr, input_.duff);
  ASSERT_TRUE(step.has_value()) << step.error();
  EXPECT_LT(step->max_relative_residual, 1.0e-8)
      << "三对角相对残差 " << step->max_relative_residual;

  const tiegcm::Grid& grid = input_.grid;
  const int time_level = state_->itp;
  const int updated = state_->itc;
  // Global interior longitudes are 3..nlon+2 (skipping periodic columns).
  // Intersect with this rank's owned range to avoid reading unowned storage.
  const int lon0 = std::max(3, domain_->Lon0());
  const int lon1 = std::min(grid.Nlon() + 2, domain_->Lon1());
  ASSERT_LE(lon0, lon1);
  double mbar_min = 1.0e300, mbar_max = 0.0;
  double tn_min = 1.0e300, tn_max = 0.0;
  for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
    for (int i = lon0; i <= lon1; ++i) {
      for (int k = 1; k <= grid.Nlev(); ++k) {
        ASSERT_TRUE(std::isfinite(state_->z(k, i, j, time_level)));
        ASSERT_TRUE(std::isfinite(work_->zg(k, i, j)));
        ASSERT_GT(state_->z(k + 1, i, j, time_level),
                  state_->z(k, i, j, time_level))
            << "位势没有随高度增加";
        ASSERT_GT(work_->zg(k + 1, i, j), work_->zg(k, i, j))
            << "zg 位势没有随高度增加";
        const double mass = state_->mbar(k, i, j, time_level);
        EXPECT_GE(mass, 4.0) << "mbar 低于氦";
        EXPECT_LE(mass, 32.0) << "mbar 高于分子氧";
        mbar_min = std::min(mbar_min, mass);
        mbar_max = std::max(mbar_max, mass);
        EXPECT_GT(state_->scht(k, i, j, time_level), 0);
        EXPECT_GT(work_->cp(k, i, j), 0);
        EXPECT_GT(work_->kt(k, i, j), 0);
        const double temperature = state_->tn(k, i, j, updated);
        ASSERT_TRUE(std::isfinite(temperature));
        EXPECT_GE(temperature, 100.0);
        EXPECT_LE(temperature, 5000.0)
            << "更新后的 TN 不在 100..5000 K @k=" << k;
        tn_min = std::min(tn_min, temperature);
        tn_max = std::max(tn_max, temperature);
      }
    }
  }
  double heat_min = 1.0e300, heat_max = 0.0;
  for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
    for (int i = lon0; i <= lon1; ++i) {
      for (int k = 1; k <= grid.Nlevp1(); ++k) {
        const double heat = work_->qtotal(k, i, j);
        ASSERT_TRUE(std::isfinite(heat)) << "qtotal 不是有限数";
        heat_min = std::min(heat_min, heat);
        heat_max = std::max(heat_max, heat);
      }
    }
  }

  // Global-scale range checks: np=1 sees the entire globe, whereas under np=16
  // each rank only sees one longitude sector and checking "both dayside and
  // nightside present" per sector would fail. Reduce across ranks first so the
  // check is identical to np=1.
  double global_min[3] = {mbar_min, tn_min, heat_min};
  double global_max[3] = {mbar_max, tn_max, heat_max};
  ASSERT_EQ(MPI_Allreduce(MPI_IN_PLACE, global_min, 3, MPI_DOUBLE, MPI_MIN,
                          MPI_COMM_WORLD),
            MPI_SUCCESS);
  ASSERT_EQ(MPI_Allreduce(MPI_IN_PLACE, global_max, 3, MPI_DOUBLE, MPI_MAX,
                          MPI_COMM_WORLD),
            MPI_SUCCESS);
  const double mbar_global_min = global_min[0];
  const double tn_global_min = global_min[1];
  const double heat_global_min = global_min[2];
  const double mbar_global_max = global_max[0];
  const double tn_global_max = global_max[1];
  const double heat_global_max = global_max[2];

  EXPECT_LE(mbar_global_min, 16.0) << "mbar 未覆盖原子氧";
  EXPECT_GE(mbar_global_max, 28.0) << "mbar 未覆盖分子氮";
  EXPECT_LT(tn_global_min, tn_global_max);
  EXPECT_GT(heat_global_max, 0.0);
  EXPECT_LT(heat_global_min, heat_global_max * 1.0e-4)
      << "太阳加热没有同时出现昼侧和夜侧";

  // Global reductions: each rank sums its owned interior grid points, then
  // Allreduce gives the global total. Longitudes 3..nlon+2 avoid double-counting
  // periodic columns; latitudes 1..nlat are naturally disjoint. np=1 and np=16
  // match up to summation order (neighbors' interior diffusivities equal this
  // rank's overlapping halos), so compare with a relative tolerance.
  //
  // Also reduce longitude-weighted Σi·f — this is not redundant: the ring
  // filter **preserves the zonal mean at every latitude** (to 1e-13), so plain
  // sums are completely blind to a disabled polar filter (verified by replacing
  // dt's tn_filter with a no-op: global sums of TN and hdt did not move a bit).
  // Weighting by i breaks longitudinal symmetry and catches such regressions.
  double tn_sum = 0.0;
  double hdt_sum = 0.0;
  double tn_weighted = 0.0;
  double hdt_weighted = 0.0;
  for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
    for (int i = lon0; i <= lon1; ++i) {
      for (int k = 1; k <= grid.Nlev(); ++k) {
        const double tn = state_->tn(k, i, j, updated);
        const double hdt = work_->hdt(k, i, j);
        tn_sum += tn;
        hdt_sum += hdt;
        tn_weighted += i * tn;
        hdt_weighted += i * hdt;
      }
    }
  }
  constexpr const char* kStepNames[4] = {"TN", "hdt", "i*TN", "i*hdt"};
  const double local[4] = {tn_sum, hdt_sum, tn_weighted, hdt_weighted};
  double reduced[4] = {0.0, 0.0, 0.0, 0.0};
  ASSERT_EQ(
      MPI_Allreduce(local, reduced, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD),
      MPI_SUCCESS);

  const std::filesystem::path reference =
      ScratchDir() / "oneday_step_reduction.txt";
  if (size_ == 1) {
    const double baseline[4] = {kReferenceTnSum, kReferenceHdtSum,
                                kReferenceTnWeightedSum,
                                kReferenceHdtWeightedSum};
    for (int n = 0; n < 4; ++n) {
      ExpectMatchesAbsoluteBaseline(reduced[n], baseline[n], kStepNames[n]);
    }
    std::ofstream out(reference);
    ASSERT_TRUE(static_cast<bool>(out)) << "写不了 " << reference.string();
    out.precision(17);
    for (const double value : reduced) {
      out << value << "\n";
    }
    return;
  }

  ASSERT_TRUE(std::filesystem::exists(reference))
      << "缺 np=1 参考 " << reference.string()
      << "；先跑 NeutralSourceStepTest.AdvancesOneStepWithPhysicalRanges";
  std::ifstream in(reference);
  double expected[4] = {0.0, 0.0, 0.0, 0.0};
  for (int n = 0; n < 4; ++n) {
    in >> expected[n];
  }
  ASSERT_TRUE(static_cast<bool>(in)) << "读不了 " << reference.string();
  for (int n = 0; n < 4; ++n) {
    const double scale =
        std::abs(expected[n]) > 1.0 ? std::abs(expected[n]) : 1.0;
    EXPECT_NEAR(reduced[n], expected[n], 1.0e-10 * scale)
        << kStepNames[n] << " 的全局和与 np=1 不一致：分解或诊断晕区交换有偏差";
  }
}

// filter_tn (dt.F:389) sits between dt's 2nd and 3rd latitude sweeps and uses
// the same implementation as filter_uv. Verify with a recording callback that
// AdvanceTemperature wires it properly: order=3, linear reconstruction, levels
// up to nlevp1, full longitude circle; also check tn and tn_nm change inside the
// nlat_filter band and stay bit-identical outside. The callback runs the real
// ring filter with MPI communication under np=16, so this test requires MPI_NP.
TEST_F(NeutralSourceStepTest, TemperatureFiltersUpdatedTnInsidePolarBand) {
  const tiegcm::Grid& grid = input_.grid;
  const tiegcm::DerivedConstants constants(grid, input_.step_seconds, 0);
  const double seconds = input_.source.start.hour * 3600.0 +
                         input_.source.start.minute * 60.0 +
                         input_.source.start.second;
  // Run a full step first to populate cp/kt/km/qtotal/hdt/cool_* in work. After
  // that tlbc == t_lbc, so StoreTemperatureBoundary is a no-op; the subsequent
  // two direct AdvanceTemperature calls see identical inputs except for the
  // filter callback.
  auto primed = tiegcm::AdvanceNeutralTemperature(
      constants, grid, *domain_, ntask_lon_, ntask_lat_,
      input_.calendar.start_year, input_.source.start.day, seconds,
      input_.forcing.f107, input_.forcing.f107a, state_.get(), work_.get(),
      nullptr, input_.duff);
  ASSERT_TRUE(primed.has_value()) << primed.error();

  const int lon0 = domain_->Lon0();
  const int lon1 = domain_->Lon1();
  const int lat0 = domain_->Lat0();
  const int lat1 = domain_->Lat1();
  const int lev1 = grid.Nlevp1();
  auto run = [&](const tiegcm::GlobalRingFilter& filter) {
    const double residual = tiegcm::AdvanceTemperature(
        constants, *state_, state_->itp, state_->itc, 1, lev1, lon0, lon1, lat0,
        lat1, grid.Nlonp4(), input_.source.start.day, work_.get(), state_.get(),
        filter);
    EXPECT_LT(residual, 1.0e-8) << "三对角相对残差 " << residual;
  };
  using Member = tiegcm::Field<4> tiegcm::State::*;
  auto snapshot = [&](Member field) {
    std::vector<double> values;
    for (int j = lat0; j <= lat1; ++j) {
      for (int i = lon0; i <= lon1; ++i) {
        for (int k = 1; k <= lev1; ++k) {
          values.push_back(((*state_).*field)(k, i, j, state_->itc));
        }
      }
    }
    return values;
  };

  run({});
  const std::vector<double> plain_tn = snapshot(&tiegcm::State::tn);
  const std::vector<double> plain_tn_nm = snapshot(&tiegcm::State::tn_nm);

  int calls = 0;
  int seen_order = 0;
  int seen_kind = -1;
  std::array<int, 2> seen_lev = {0, 0};
  std::array<int, 2> seen_lon = {0, 0};
  const tiegcm::GlobalRingFilter real =
      tiegcm::MakeGlobalRingFilter(constants, grid, *domain_, ntask_lon_);
  const tiegcm::GlobalRingFilter recording = [&](tiegcm::Field<3>* f, int order,
                                                 tiegcm::RingFilterKind kind) {
    ++calls;
    seen_order = order;
    seen_kind = static_cast<int>(kind);
    seen_lev = {f->Origin()[0],
                f->Origin()[0] + static_cast<int>(f->Extent()[0]) - 1};
    seen_lon = {f->Origin()[1],
                f->Origin()[1] + static_cast<int>(f->Extent()[1]) - 1};
    real(f, order, kind);
  };
  run(recording);
  const std::vector<double> filtered_tn = snapshot(&tiegcm::State::tn);
  const std::vector<double> filtered_tn_nm = snapshot(&tiegcm::State::tn_nm);

  EXPECT_EQ(calls, 1) << "filter_tn 每步只调一次";
  EXPECT_EQ(seen_order, 3);
  EXPECT_EQ(seen_kind, static_cast<int>(tiegcm::RingFilterKind::kLinear));
  EXPECT_EQ(seen_lev[0], 1);
  EXPECT_EQ(seen_lev[1], lev1) << "filter_tn 的层到 nlevp1，与 filter_uv 不同";
  EXPECT_EQ(seen_lon[0], 1);
  EXPECT_EQ(seen_lon[1], grid.Nlonp4()) << "收集来的场必须是整圈经度";

  // tn_nm is smoothed from tn in dt.F:399's 3rd sweep, so it must change too —
  // pinning filter_tn before smoothing (moving it after sweep 3 would hide this).
  auto compare = [&](const char* name, const std::vector<double>& plain,
                     const std::vector<double>& filtered) {
    ASSERT_EQ(plain.size(), filtered.size());
    int changed_in_band = 0;
    int in_band_lats = 0;
    std::size_t slot = 0;
    for (int j = lat0; j <= lat1; ++j) {
      const bool in_band = constants.FilterChunks(j) != 0;
      if (in_band) {
        ++in_band_lats;
      }
      for (int i = lon0; i <= lon1; ++i) {
        for (int k = 1; k <= lev1; ++k, ++slot) {
          if (in_band) {
            if (plain[slot] != filtered[slot]) {
              ++changed_in_band;
            }
          } else {
            // ringfilter returns early when nchnk==0; outside the band must remain bitwise identical.
            EXPECT_EQ(plain[slot], filtered[slot])
                << name << " 在 nlat_filter 圈外被改了 @k=" << k << " i=" << i
                << " j=" << j;
          }
        }
      }
    }
    if (in_band_lats > 0) {
      EXPECT_GT(changed_in_band, 0)
          << "极区圈内的 " << name << " 一点都没被 filter_tn 改动";
    }
  };
  compare("tn", plain_tn, filtered_tn);
  compare("tn_nm", plain_tn_nm, filtered_tn_nm);
}

// AdvanceDynamics is the orchestrator in dynamics.F. With only temperature+wind
// enabled it must be bitwise identical to calling AdvanceNeutralTemperature +
// AdvanceWind directly — it only controls ordering and switches without
// introducing numerical differences. Guards existing parity from WP2 onward.
TEST_F(NeutralSourceStepTest, DynamicsEntryMatchesTheTwoDirectCalls) {
  const tiegcm::Grid& grid = input_.grid;
  const tiegcm::DerivedConstants constants(grid, input_.step_seconds, 0);
  const double seconds = input_.source.start.hour * 3600.0 +
                         input_.source.start.minute * 60.0 +
                         input_.source.start.second;

  auto prepared = tiegcm::PrepareNeutralTemperature(
      constants, grid, *domain_, ntask_lon_, ntask_lat_,
      input_.calendar.start_year, input_.source.start.day, seconds,
      input_.forcing.f107, input_.forcing.f107a, state_.get(), work_.get(),
      nullptr, nullptr, input_.duff);
  ASSERT_TRUE(prepared.has_value()) << prepared.error();
  // Exact same callback injected inside AdvanceDynamics so both paths are
  // bitwise comparable. 2026-10-18: production path also applies glp periodic
  // wrap after ExchangeHalo3d (duv.F:647-649); must match here or periodic
  // columns diverge between paths.
  const tiegcm::ZtmpHaloExchanger halo = [&](tiegcm::Field<3>* ztmp) {
    tiegcm::ExchangeHalo3d(grid, *domain_, ntask_lon_, ntask_lat_, {ztmp});
    tiegcm::PeriodicLons3d(grid, *domain_, ntask_lon_, 1, grid.Nlevp1(),
                           domain_->Lat0(), domain_->Lat1(), ztmp);
  };
  const tiegcm::GlobalRingFilter uv_filter =
      tiegcm::MakeGlobalRingFilter(constants, grid, *domain_, ntask_lon_);
  // lamdas precedes duv (dynamics.F:418-441) and reads only itp fields while
  // the temperature step only writes itc, so its order relative to AdvanceWind
  // would be bitwise equivalent; however drag coefficients must be ready before
  // duv's ion drag consumes lxx/lyy/lxy/lyx and ui/vi.
  const auto& magnetic =
      tiegcm::testing::CachedMagField(grid, 2002.0 + 81.0 / 366.0);
  ASSERT_TRUE(magnetic.has_value()) << magnetic.error();
  // elden also precedes lamdas: lamdas's ne = op+o2p+nplus+n2p+nop needs the
  // three minor ions elden writes, so omitting it breaks equivalence.
  // oplus precedes elden (dynamics.F:325 and 371): it writes op/op_nm at itc
  // and xiop2p/xiop2d, which are the exact three sources elden needs. Both paths
  // use separate workspaces so bitwise identity proves no hidden cross-call state.
  const tiegcm::OplusMagnetic oplus_field =
      tiegcm::SampleOplusMagnetic(grid, *magnetic);
  tiegcm::OplusScratch direct_scratch(grid, domain_->Lon0(), domain_->Lon1(),
                                      domain_->Lat0(), domain_->Lat1());
  // Separate minor-species workspace per path: `data` holds per-species
  // sources/sinks and BCs (Fortran's n2d_module/n4s_module); `scratch` holds
  // minor's local arrays reused sequentially across species.
  tiegcm::MinorSpeciesData direct_minor_data(
      grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(), domain_->Lat1());
  tiegcm::MinorScratch direct_minor_scratch(
      grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(), domain_->Lat1());
  // Separate fs for comp_o2o per path: in Fortran it is a chemrates_module array
  // surviving across comp_o2o and comp's latitude loop. Bitwise parity proves
  // no hidden state.
  tiegcm::MajorChemistry direct_fs(grid, domain_->Lon0(), domain_->Lon1(),
                                   domain_->Lat0(), domain_->Lat1());
  // Separate comp scratch per path: stores cross-latitude shapes of the three
  // upd fields between filter_o2o and time smoothing, plus assembled block coeffs.
  tiegcm::MajorSpeciesScratch direct_major_scratch(
      grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(), domain_->Lat1());
  direct_major_scratch.keep_blocks = true;
  const tiegcm::OplusEnvironment direct_env{constants,        grid,
                                            *domain_,         ntask_lon_,
                                            ntask_lat_,       input_.nstep_sub,
                                            input_.ionosphere};
  tiegcm::AdvanceOplus(direct_env, oplus_field, uv_filter, *work_,
                       &direct_scratch, state_.get());
  tiegcm::SolveElectronDensity(constants, grid, *work_, domain_->Lon0(),
                               domain_->Lon1(), domain_->Lat0(),
                               domain_->Lat1(), state_.get());
  tiegcm::ComputeIonDrag(grid, *state_, state_->itp, domain_->Lon0(),
                         domain_->Lon1(), domain_->Lat0(), domain_->Lat1(),
                         *magnetic, input_.ionosphere.colfac, state_.get());
  // comp_n2d + minor_n2d (dynamics.F:470-502): after lamdas and before qjion,
  // matching AdvanceDynamics line for line. Separate data/scratch per path so
  // bitwise identity proves no hidden cross-call state (same pattern as oplus).
  for (int lat = domain_->Lat0(); lat <= domain_->Lat1(); ++lat) {
    tiegcm::CompN2D(constants, *state_, state_->itp, *work_, 1, grid.Nlevp1(),
                    domain_->Lon0(), domain_->Lon1(), lat, &direct_minor_data);
  }
  const tiegcm::MinorEnvironment direct_minor_env{
      &constants,
      &grid,
      &*domain_,
      ntask_lon_,
      ntask_lat_,
      uv_filter,
      tiegcm::SpeciesBoundaryMatrix(constants.Dz()),
      &work_->tlbc,
      input_.source.start.day};
  tiegcm::AdvanceMinor(direct_minor_env, tiegcm::kMinorN2D, direct_minor_data,
                       &direct_minor_scratch, &state_->n2d, &state_->n2d_nm,
                       state_.get());

  // comp_n4s + minor_n4s (dynamics.F:516-551): immediately after minor_n2d
  // because comp_n4s reads n2d at itc (just written above). Scratch is reused
  // across species — the kernel overwrites every scratch array it reads, while
  // separate data per path verifies no hidden cross-call state.
  tiegcm::MinorSpeciesData direct_minor_n4s_data(
      grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(), domain_->Lat1());
  for (int lat = domain_->Lat0(); lat <= domain_->Lat1(); ++lat) {
    tiegcm::CompN4S(constants, *state_, state_->itp, *work_, 1, grid.Nlevp1(),
                    domain_->Lon0(), domain_->Lon1(), lat,
                    &direct_minor_n4s_data);
  }
  tiegcm::AdvanceMinor(direct_minor_env, tiegcm::kMinorN4S,
                       direct_minor_n4s_data, &direct_minor_scratch,
                       &state_->n4s, &state_->n4s_nm, state_.get());

  // comp_no + minor_no (dynamics.F:565-593): n2d comes from itc (current step)
  // while n4s comes from itp (previous step) — one step behind n4s, so only the
  // ordering relative to n2d is strict.
  tiegcm::MinorSpeciesData direct_minor_no_data(
      grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(), domain_->Lat1());
  for (int lat = domain_->Lat0(); lat <= domain_->Lat1(); ++lat) {
    tiegcm::CompNO(constants, *state_, state_->itp, *work_, 1, grid.Nlevp1(),
                   domain_->Lon0(), domain_->Lon1(), lat,
                   &direct_minor_no_data);
  }
  tiegcm::AdvanceMinor(direct_minor_env, tiegcm::kMinorNO, direct_minor_no_data,
                       &direct_minor_scratch, &state_->no, &state_->no_nm,
                       state_.get());

  // comp_ar + minor_ar (dynamics.F:610-629): right after minor_no. comp_ar
  // reads no fields, only the alloc_ar profile (recomputed here as in
  // AdvanceDynamics), with zero production and loss — testing pure transport.
  tiegcm::MinorSpeciesData direct_minor_ar_data(
      grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(), domain_->Lat1());
  const std::vector<double> direct_ar_glbm = tiegcm::ArgonGlcmProfile(grid);
  for (int lat = domain_->Lat0(); lat <= domain_->Lat1(); ++lat) {
    tiegcm::CompAR(direct_ar_glbm, domain_->Lon0(), domain_->Lon1(), lat,
                   &direct_minor_ar_data);
  }
  tiegcm::AdvanceMinor(direct_minor_env, tiegcm::kMinorAR, direct_minor_ar_data,
                       &direct_minor_scratch, &state_->ar, &state_->ar_nm,
                       state_.get());

  // qjnno (dynamics.F:648-658) precedes qjion (666); both accumulate onto
  // work->qtotal. Reads n2d at itc (from minor_n2d above) and no/n4s at itp.
  for (int lat = domain_->Lat0(); lat <= domain_->Lat1(); ++lat) {
    tiegcm::NoChemistryHeating(constants, *state_, state_->itp, 1,
                               grid.Nlevp1(), domain_->Lon0(), domain_->Lon1(),
                               lat, work_.get());
  }

  // qjion -> qjoule_ti -> settei -> dt: matching AdvanceDynamics line for line
  // (dynamics.F:666/692/715/857). qjion and settei both accumulate onto
  // work->qtotal, so dt must follow them to consume the full qtotal; calling the
  // legacy AdvanceNeutralTemperature (dt before oplus) would leave qtotal and
  // te/ti off.
  for (int lat = domain_->Lat0(); lat <= domain_->Lat1(); ++lat) {
    tiegcm::IonChemistryHeating(constants, *state_, state_->itp, 1,
                                grid.Nlevp1(), domain_->Lon0(), domain_->Lon1(),
                                lat, work_.get());
  }
  tiegcm::JouleHeatingIon(constants, *state_, state_->itp, 1, grid.Nlevp1(),
                          domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
                          domain_->Lat1(), work_.get());
  const tiegcm::ElectronTemperatureConfig te_config{
      input_.forcing.f107, input_.ionosphere.electron_heating,
      input_.ionosphere.te_cap, input_.ionosphere.ti_cap};
  tiegcm::SolveElectronTemperature(
      constants, *state_, state_->itp, state_->itc, oplus_field, te_config, 1,
      grid.Nlevp1(), domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
      domain_->Lat1(), grid.Nlonp4(), work_.get(), state_.get());

  // qjoule_tn (dynamics.F:815) sits after settei and before dt, ungated. It
  // reads omega and scht at itp — ignoring swdot's itc output from this step.
  for (int lat = domain_->Lat0(); lat <= domain_->Lat1(); ++lat) {
    tiegcm::JouleHeatingNeutral(*state_, state_->itp, 1, grid.Nlevp1(),
                                domain_->Lon0(), domain_->Lon1(), lat, 1.5,
                                work_.get());
  }
  const tiegcm::GlobalRingFilter tn_filter =
      tiegcm::MakeGlobalRingFilter(constants, grid, *domain_, ntask_lon_);
  const double temp_direct = tiegcm::AdvanceTemperature(
      constants, *state_, state_->itp, state_->itc, 1, grid.Nlevp1(),
      domain_->Lon0(), domain_->Lon1(), domain_->Lat0(), domain_->Lat1(),
      grid.Nlonp4(), input_.source.start.day, work_.get(), state_.get(),
      tn_filter);
  const tiegcm::IonDrag drag{&state_->ui,  &state_->vi,  &state_->lxx,
                             &state_->lyy, &state_->lxy, &state_->lyx,
                             &state_->fe,  &state_->fn};
  const double wind_direct = tiegcm::AdvanceWind(
      constants, *state_, state_->itp, state_->itc, 1, grid.Nlevp1(),
      domain_->Lon0(), domain_->Lon1(), domain_->Lat0(), domain_->Lat1(),
      grid.Nlonp4(), input_.source.start.day, &drag, work_.get(), state_.get(),
      halo, uv_filter);

  // comp_o2o (dynamics.F:938-953) and comp (960) are the last step items,
  // matching AdvanceDynamics. fs is only read by comp, and comp's o2/o1/he and
  // *_nm outputs have no further consumers this step (dt/duv already finished
  // reading itp), so any divergence here can only come from comp itself.
  for (int lat = domain_->Lat0(); lat <= domain_->Lat1(); ++lat) {
    tiegcm::CompO2O(constants, *state_, state_->itp, *work_, 1, grid.Nlevp1(),
                    domain_->Lon0(), domain_->Lon1(), lat, &direct_fs);
  }
  const tiegcm::MajorSpeciesEnvironment direct_major_env{
      &constants,
      &grid,
      &*domain_,
      ntask_lon_,
      ntask_lat_,
      uv_filter,
      tiegcm::SpeciesBoundaryMatrix(constants.Dz()),
      &work_->tlbc,
      false,
      {},
      input_.source.start.day};
  tiegcm::AdvanceMajorSpecies(direct_major_env, direct_fs,
                              &direct_major_scratch, *work_, state_.get());

  tiegcm::State staged(grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
                       domain_->Lat1());
  tiegcm::ThermalWorkspace staged_work(grid, domain_->Lon0(), domain_->Lon1(),
                                       domain_->Lat0(), domain_->Lat1());
  auto read = tiegcm::ReadSource(
      input_.source.file, input_.source.start, input_.physics, grid, *domain_,
      &staged,
      tiegcm::SourceBoundaries{&staged_work.tlbc, &staged_work.ulbc,
                               &staged_work.vlbc, &staged_work.tlbc_nm,
                               &staged_work.ulbc_nm, &staged_work.vlbc_nm});
  ASSERT_TRUE(read.has_value()) << read.error();
  SeedNewBoundary(&staged_work);

  tiegcm::DynamicsStepConfig config;
  config.day = input_.source.start.day;
  config.constants = &constants;
  config.grid = &grid;
  config.domain = &*domain_;
  config.ntask_lon = ntask_lon_;
  config.ntask_lat = ntask_lat_;
  config.year = input_.calendar.start_year;
  config.f107 = input_.forcing.f107;
  config.f107a = input_.forcing.f107a;
  config.ionosphere = input_.ionosphere;
  config.nstep_sub = input_.nstep_sub;
  config.oplus_magnetic = &oplus_field;
  tiegcm::OplusScratch staged_scratch(grid, domain_->Lon0(), domain_->Lon1(),
                                      domain_->Lat0(), domain_->Lat1());
  config.oplus_scratch = &staged_scratch;
  tiegcm::MinorSpeciesData staged_minor_data(
      grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(), domain_->Lat1());
  tiegcm::MinorSpeciesData staged_minor_n4s_data(
      grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(), domain_->Lat1());
  tiegcm::MinorSpeciesData staged_minor_no_data(
      grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(), domain_->Lat1());
  tiegcm::MinorSpeciesData staged_minor_ar_data(
      grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(), domain_->Lat1());
  tiegcm::MinorScratch staged_minor_scratch(
      grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(), domain_->Lat1());
  tiegcm::MajorChemistry staged_fs(grid, domain_->Lon0(), domain_->Lon1(),
                                   domain_->Lat0(), domain_->Lat1());
  tiegcm::MajorSpeciesScratch staged_major_scratch(
      grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(), domain_->Lat1());
  staged_major_scratch.keep_blocks = true;
  config.o2o_fs = &staged_fs;
  config.major_scratch = &staged_major_scratch;
  config.minor_n2d = &staged_minor_data;
  config.minor_n4s = &staged_minor_n4s_data;
  config.minor_no = &staged_minor_no_data;
  config.minor_ar = &staged_minor_ar_data;
  config.minor_scratch = &staged_minor_scratch;
  config.work = &staged_work;
  config.magnetic = &*magnetic;
  // tiegcm_1day.json is originally dynamo=1, whereas C++ currently only runs
  // the degraded config in doc 20 §3, so explicitly disable the three unwired
  // switches. calc_helium is consumed by comp starting in WP5-2: enabling it
  // rejects the whole step (laplacian and he_coefs arrive in WP7). The source
  // history still has calc_helium=1 (HE is a real profile rather than pshelb),
  // which does not affect this step's reductions since comp is last and its
  // o2/o1/he itc outputs are unread this step — proven by the four wind and
  // temperature baselines staying bit-identical.
  config.physics.dynamo = false;
  config.physics.aurora = false;
  config.physics.calc_helium = false;

  auto orchestrated =
      tiegcm::AdvanceDynamics(config, input_.source.start, &staged);
  ASSERT_TRUE(orchestrated.has_value()) << orchestrated.error();
  EXPECT_DOUBLE_EQ(orchestrated->temperature_max_relative_residual,
                   temp_direct);
  EXPECT_DOUBLE_EQ(orchestrated->wind_max_relative_residual, wind_direct);
  EXPECT_LT(orchestrated->wind_max_relative_residual, 1.0e-8)
      << "块三对角相对残差 " << orchestrated->wind_max_relative_residual;

  using Member = tiegcm::Field<4> tiegcm::State::*;
  const std::vector<std::pair<const char*, Member>> members = {
      {"tn", &tiegcm::State::tn},
      {"un", &tiegcm::State::un},
      {"vn", &tiegcm::State::vn},
      {"o2", &tiegcm::State::o2},
      {"o1", &tiegcm::State::o1},
      {"he", &tiegcm::State::he},
      {"op", &tiegcm::State::op},
      {"n2d", &tiegcm::State::n2d},
      {"n4s", &tiegcm::State::n4s},
      {"no", &tiegcm::State::no},
      {"ar", &tiegcm::State::ar},
      {"ti", &tiegcm::State::ti},
      {"te", &tiegcm::State::te},
      {"ne", &tiegcm::State::ne},
      {"omega", &tiegcm::State::omega},
      {"o2p", &tiegcm::State::o2p},
      {"z", &tiegcm::State::z},
      {"poten", &tiegcm::State::poten},
      {"tn_nm", &tiegcm::State::tn_nm},
      {"un_nm", &tiegcm::State::un_nm},
      {"vn_nm", &tiegcm::State::vn_nm},
      {"o2_nm", &tiegcm::State::o2_nm},
      {"o1_nm", &tiegcm::State::o1_nm},
      {"he_nm", &tiegcm::State::he_nm},
      {"op_nm", &tiegcm::State::op_nm},
      {"n2d_nm", &tiegcm::State::n2d_nm},
      {"n4s_nm", &tiegcm::State::n4s_nm},
      {"no_nm", &tiegcm::State::no_nm},
      {"ar_nm", &tiegcm::State::ar_nm},
      {"mbar", &tiegcm::State::mbar},
      {"barm", &tiegcm::State::barm},
      {"xnmbar", &tiegcm::State::xnmbar},
      {"xnmbari", &tiegcm::State::xnmbari},
      {"scht", &tiegcm::State::scht},
      {"schti", &tiegcm::State::schti},
      {"vc", &tiegcm::State::vc},
  };
  EXPECT_EQ(members.size(), 36u);
  for (const auto& [name, member] : members) {
    ExpectBitwiseEqual(name, (*state_).*member, staged.*member);
  }
  // All three species rows of fs must match bitwise. comp_o2o only reads 12 itp
  // fields plus this step's 3D diagnostics and only writes fs — zero effect on
  // state; matching fs also proves no hidden cross-latitude state. (The claim
  // that nothing consumes o2/o1/he at itc this step is verified in
  // fortran_reference's ledger, doc 20 §6.20.)
  constexpr const char* kFsRows[3] = {"fs(O2 row)", "fs(O row)", "fs(He row)"};
  for (int isp = 1; isp <= 3; ++isp) {
    ExpectBitwiseEqual(kFsRows[isp - 1], direct_fs.row(isp),
                       staged_fs.row(isp));
  }
  // The block-tridiagonal coefficients saved by comp (for the last latitude)
  // must also match bitwise: an earlier assembly fingerprint than o2/o1/he that
  // surfaces any index or time-level mismatch immediately.
  constexpr const char* kBlockNames[4] = {"block_p", "block_q", "block_r",
                                          "block_f"};
  ExpectBitwiseEqual(kBlockNames[0], direct_major_scratch.block_p,
                     staged_major_scratch.block_p);
  ExpectBitwiseEqual(kBlockNames[1], direct_major_scratch.block_q,
                     staged_major_scratch.block_q);
  ExpectBitwiseEqual(kBlockNames[2], direct_major_scratch.block_r,
                     staged_major_scratch.block_r);
  ExpectBitwiseEqual(kBlockNames[3], direct_major_scratch.block_f,
                     staged_major_scratch.block_f);
  EXPECT_EQ(staged.itp, state_->itp);
  EXPECT_EQ(staged.itc, state_->itc);

  // Wind range: source UN/VN are ~±2.3e4 cm/s and must not blow up in one step.
  // Reduce the polar nlat_filter band separately: Fortran runs ringfilter on
  // un_upd/vn_upd every step (duv.F:488-491, 908) to damp grid-scale noise from
  // meridian convergence; C++ does the same via AdvanceWind's uv_filter. Without
  // it, polar winds jump to 2.9e5 cm/s in one step (j=1,72, glat=±88.75°).
  const int polar = constants.NlatFilter();
  ASSERT_GT(polar, 0) << "nlat=" << grid.Nlat()
                      << " 在 cons.F:331-361 里没有 nlat_filter";
  const int lon0 = std::max(3, domain_->Lon0());
  const int lon1 = std::min(grid.Nlon() + 2, domain_->Lon1());
  double wind_min = 1.0e300;
  double wind_max = -1.0e300;
  double polar_wind_max = -1.0e300;
  for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
    const bool in_polar_band = constants.FilterChunks(j) != 0;
    EXPECT_EQ(in_polar_band, j <= polar || j > grid.Nlat() - polar)
        << "FilterChunks 与 nlat_filter 的圈定义不一致 @j=" << j;
    for (int i = lon0; i <= lon1; ++i) {
      for (int k = 1; k <= grid.Nlev(); ++k) {
        const double un = staged.un(k, i, j, staged.itc);
        const double vn = staged.vn(k, i, j, staged.itc);
        ASSERT_TRUE(std::isfinite(un)) << "UN 不是有限数 @k=" << k;
        ASSERT_TRUE(std::isfinite(vn)) << "VN 不是有限数 @k=" << k;
        EXPECT_LT(std::abs(un), 1.0e5) << "UN 超界 @j=" << j << " k=" << k;
        EXPECT_LT(std::abs(vn), 1.0e5) << "VN 超界 @j=" << j << " k=" << k;
        wind_min = std::min(wind_min, std::min(un, vn));
        wind_max = std::max(wind_max, std::max(un, vn));
        if (in_polar_band) {
          polar_wind_max =
              std::max(polar_wind_max, std::max(std::abs(un), std::abs(vn)));
        }
      }
    }
  }
  ASSERT_EQ(MPI_Allreduce(MPI_IN_PLACE, &wind_min, 1, MPI_DOUBLE, MPI_MIN,
                          MPI_COMM_WORLD),
            MPI_SUCCESS);
  ASSERT_EQ(MPI_Allreduce(MPI_IN_PLACE, &wind_max, 1, MPI_DOUBLE, MPI_MAX,
                          MPI_COMM_WORLD),
            MPI_SUCCESS);
  ASSERT_EQ(MPI_Allreduce(MPI_IN_PLACE, &polar_wind_max, 1, MPI_DOUBLE, MPI_MAX,
                          MPI_COMM_WORLD),
            MPI_SUCCESS);
  EXPECT_LT(wind_min, 0.0) << "风场没有负分量";
  EXPECT_GT(wind_max, 1.0e3) << "风场弱得不像有潮汐";
  // With filter_uv enabled, polar band peak is 2.27e4 cm/s (on par with 2.23e4
  // outside), vs 2.9e5 without it; 5.0e4 cleanly separates the two.
  EXPECT_LT(polar_wind_max, 5.0e4)
      << "nlat_filter 圈内的风太大，duv.F:488-491 的 filter_uv 大概没接上";

  // TE/TI range and clamping (doc 20 §7 acceptance criteria). settei clamps Te
  // to [Tn(itp), te_cap] and Ti to [Tn(itp), ti_cap] (settei.F:672-719), and
  // writes spval=1e36 at the top level lev1. Check clamping bounds and top-level
  // sentinel point-by-point — testing settei structure ((2/7) power, algebraic
  // Ti, clamps, top-level special case) rather than exact numerics (Fortran
  // parity at 1.2e-7 is in test_fortran_reference). Uses Tn(itp) because settei
  // clamps against the time_level it reads while dt only writes itc.
  const double te_cap = input_.ionosphere.te_cap;
  const double ti_cap = input_.ionosphere.ti_cap;
  constexpr double kSpval = 1.0e36;
  double te_max = -1.0e300;
  double ti_max = -1.0e300;
  for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
    for (int i = domain_->Lon0(); i <= domain_->Lon1(); ++i) {
      EXPECT_DOUBLE_EQ(staged.te(grid.Nlevp1(), i, j, staged.itc), kSpval)
          << "TE 顶层不是 spval @i=" << i << " j=" << j;
      EXPECT_DOUBLE_EQ(staged.ti(grid.Nlevp1(), i, j, staged.itc), kSpval)
          << "TI 顶层不是 spval @i=" << i << " j=" << j;
      for (int k = 1; k <= grid.Nlev(); ++k) {
        const double te = staged.te(k, i, j, staged.itc);
        const double ti = staged.ti(k, i, j, staged.itc);
        const double tn = staged.tn(k, i, j, staged.itp);
        ASSERT_TRUE(std::isfinite(te)) << "TE 不是有限数 @k=" << k;
        ASSERT_TRUE(std::isfinite(ti)) << "TI 不是有限数 @k=" << k;
        EXPECT_GE(te, tn) << "TE 掉到 Tn 以下 @k=" << k << " i=" << i;
        EXPECT_LE(te, te_cap) << "TE 超过 te_cap @k=" << k << " i=" << i;
        EXPECT_GE(ti, tn) << "TI 掉到 Tn 以下 @k=" << k << " i=" << i;
        EXPECT_LE(ti, ti_cap) << "TI 超过 ti_cap @k=" << k << " i=" << i;
        te_max = std::max(te_max, te);
        ti_max = std::max(ti_max, ti);
      }
    }
  }
  ASSERT_EQ(MPI_Allreduce(MPI_IN_PLACE, &te_max, 1, MPI_DOUBLE, MPI_MAX,
                          MPI_COMM_WORLD),
            MPI_SUCCESS);
  ASSERT_EQ(MPI_Allreduce(MPI_IN_PLACE, &ti_max, 1, MPI_DOUBLE, MPI_MAX,
                          MPI_COMM_WORLD),
            MPI_SUCCESS);
  // Topside ionosphere should heat to >1000 K (§7: TE ~1000-3000 K, TI
  // ~1000-2500 K), well above the ~200 K neutral floor; upper bound is the cap.
  // Reduce global max once so np=1 and np=16 check the same criterion.
  EXPECT_GT(te_max, 1.0e3) << "TE 峰值太低，电离层没被加热：" << te_max;
  EXPECT_LE(te_max, te_cap) << "TE 峰值 " << te_max;
  EXPECT_GT(ti_max, 5.0e2) << "TI 峰值太低：" << ti_max;
  EXPECT_LE(ti_max, ti_cap) << "TI 峰值 " << ti_max;

  // np=1 vs np=16 consistency. Both filter_w (swdot.F:68) and filter_uv
  // (duv.F:488-491) gather the full longitude circle to rank_lon==0, filter,
  // and scatter back; compare global UN/VN and |OMEGA| sums across
  // decompositions. |OMEGA| is used because signed omega cancels heavily, making
  // relative tolerance meaningless. The last three sums are longitude-weighted
  // for the same reason as above: ring filtering preserves the zonal mean.
  double local_sums[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
    for (int i = lon0; i <= lon1; ++i) {
      for (int k = 1; k <= grid.Nlev(); ++k) {
        const double un = staged.un(k, i, j, staged.itc);
        const double vn = staged.vn(k, i, j, staged.itc);
        const double omega = std::abs(staged.omega(k, i, j, staged.itc));
        local_sums[0] += un;
        local_sums[1] += vn;
        local_sums[2] += omega;
        local_sums[3] += i * un;
        local_sums[4] += i * vn;
        local_sums[5] += i * omega;
      }
    }
  }
  double sums[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  ASSERT_EQ(
      MPI_Allreduce(local_sums, sums, 6, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD),
      MPI_SUCCESS);
  constexpr const char* kWindNames[6] = {"UN",   "VN",   "|OMEGA|",
                                         "i*UN", "i*VN", "i*|OMEGA|"};
  constexpr double kWindBaseline[6] = {
      kReferenceUnSum,         kReferenceVnSum,
      kReferenceOmegaAbsSum,   kReferenceUnWeightedSum,
      kReferenceVnWeightedSum, kReferenceOmegaAbsWeightedSum};
  const std::filesystem::path wind_reference =
      ScratchDir() / "oneday_wind_reduction.txt";
  if (size_ == 1) {
    for (int n = 0; n < 6; ++n) {
      ExpectMatchesAbsoluteBaseline(sums[n], kWindBaseline[n], kWindNames[n]);
    }
    std::ofstream out(wind_reference);
    ASSERT_TRUE(static_cast<bool>(out)) << "写不了 " << wind_reference.string();
    out.precision(17);
    for (const double value : sums) {
      out << value << "\n";
    }
  } else {
    ASSERT_TRUE(std::filesystem::exists(wind_reference))
        << "缺 np=1 参考 " << wind_reference.string()
        << "；先在 np=1 下跑一遍这个用例";
    std::ifstream in(wind_reference);
    for (int n = 0; n < 6; ++n) {
      double expected = 0.0;
      in >> expected;
      ASSERT_TRUE(static_cast<bool>(in))
          << "读不了 " << wind_reference.string();
      const double scale = std::abs(expected) > 1.0 ? std::abs(expected) : 1.0;
      EXPECT_NEAR(sums[n], expected, 1.0e-10 * scale)
          << kWindNames[n]
          << " 的全局和与 np=1 不一致：环滤波的收发或分解有偏差";
    }
  }

  // Seven lamdas outputs + three minor ions from elden + four 3D outputs from
  // oplus: orchestrated and direct calls must match bitwise. This also pins the
  // call sites (AdvanceDynamics invokes AdvanceOplus, SolveElectronDensity, and
  // ComputeIonDrag), time level read (itp), and index bounds (domain's
  // lon0:lon1, lat0:lat1), which the direct calls above mirror.
  using Volume = tiegcm::Field<3> tiegcm::State::*;
  const std::vector<std::pair<const char*, Volume>> drag_members = {
      {"ped", &tiegcm::State::ped},       {"hall", &tiegcm::State::hall},
      {"lam1", &tiegcm::State::lam1},     {"lxx", &tiegcm::State::lxx},
      {"lyy", &tiegcm::State::lyy},       {"lxy", &tiegcm::State::lxy},
      {"lyx", &tiegcm::State::lyx},       {"nplus", &tiegcm::State::nplus},
      {"n2p", &tiegcm::State::n2p},       {"nop", &tiegcm::State::nop},
      {"xiop2p", &tiegcm::State::xiop2p}, {"xiop2d", &tiegcm::State::xiop2d},
      {"fe", &tiegcm::State::fe},         {"fn", &tiegcm::State::fn}};
  EXPECT_EQ(drag_members.size(), 14u);
  for (const auto& [name, member] : drag_members) {
    ExpectBitwiseEqual(name, (*state_).*member, staged.*member);
  }

  // Unwired 3D diagnostics must stay at their constructor-initialized zero, not
  // leftover garbage. wn/ui/vi/wi/ex/ey/ez/etot are ionvel and geographic E-field
  // (WP3-4b, WP7).
  for (const tiegcm::Field<3>* volume :
       {&staged.wn, &staged.ui, &staged.vi, &staged.wi, &staged.ex, &staged.ey,
        &staged.ez, &staged.etot}) {
    for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
      for (int i = lon0; i <= lon1; ++i) {
        for (int k = 1; k <= grid.Nlevp1(); ++k) {
          ASSERT_DOUBLE_EQ((*volume)(k, i, j), 0.0)
              << "还没接线的三维诊断被写进了非零值";
        }
      }
    }
  }

  // The 14 wired fields must be nonzero on this rank's interior points: all-zero
  // would mean AdvanceDynamics never called oplus, elden, or lamdas.
  for (const auto& [name, member] : drag_members) {
    double magnitude = 0.0;
    for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
      for (int i = lon0; i <= lon1; ++i) {
        for (int k = 1; k <= grid.Nlevp1(); ++k) {
          magnitude = std::max(magnitude, std::abs((staged.*member)(k, i, j)));
        }
      }
    }
    EXPECT_GT(magnitude, 0.0) << name << " 整块都是 0，没接进动力学步";
  }
}

// WP6-1: advancing two steps via the main loop must match calling
// AdvanceDynamics twice manually, bit-for-bit.
//
// This is the **first test to advance physics twice**. All prior tests run one
// step, hiding three structural invariants: whether end-of-step `SwapTime`
// pairs properly with start-of-step `FillHalos` (reversing them feeds the new
// step yesterday's halos), whether `*_nm` levels actually receive n-1 (written
// once in a 1-step run, comparing the same buffer), and whether time-smoothing
// weights consume the **previous step's** state (in a 1-step run n-1 and itp
// coincide, so even 0.5/0.5 weights pass silently). Thus this test is not a
// tautology ("loop == two calls"), but the only place where those three bugs
// surface on **step 2** — a single off-by-one between loop and orchestrator
// diverges the final states.
//
// Criterion shape: each path owns a full scratch bundle (State,
// ThermalWorkspace, oplus/major/minor scratches), since sharing any scratch
// between paths would mask hidden cross-call state (same design as §6.13/§6.20).
TEST_F(NeutralSourceStepTest, TwoStepLoopMatchesTwoSequentialDynamicsCalls) {
  const tiegcm::Grid& grid = input_.grid;
  const tiegcm::DerivedConstants constants(grid, input_.step_seconds, 0);
  const auto& magnetic =
      tiegcm::testing::CachedMagField(grid, 2002.0 + 81.0 / 366.0);
  ASSERT_TRUE(magnetic.has_value()) << magnetic.error();
  const tiegcm::OplusMagnetic oplus_field =
      tiegcm::SampleOplusMagnetic(grid, *magnetic);

  struct Bundle {
    std::unique_ptr<tiegcm::State> state;
    std::unique_ptr<tiegcm::ThermalWorkspace> work;
    std::unique_ptr<tiegcm::OplusScratch> oplus;
    std::unique_ptr<tiegcm::MinorSpeciesData> n2d;
    std::unique_ptr<tiegcm::MinorSpeciesData> n4s;
    std::unique_ptr<tiegcm::MinorSpeciesData> no;
    std::unique_ptr<tiegcm::MinorSpeciesData> ar;
    std::unique_ptr<tiegcm::MinorScratch> minor_scratch;
    std::unique_ptr<tiegcm::MajorChemistry> fs;
    std::unique_ptr<tiegcm::MajorSpeciesScratch> major;
  };
  // Each bundle starts from the same source history: ReadSource fills itp and
  // six lower boundaries, then seeds t_lbc from tlbc per fixture convention
  // (GSWM is out of scope here, so prepare hook is left empty — both paths run
  // the same no-op without affecting bitwise comparability).
  auto make_bundle = [&]() {
    Bundle b;
    b.state =
        std::make_unique<tiegcm::State>(grid, domain_->Lon0(), domain_->Lon1(),
                                        domain_->Lat0(), domain_->Lat1());
    b.work = std::make_unique<tiegcm::ThermalWorkspace>(
        grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
        domain_->Lat1());
    b.oplus = std::make_unique<tiegcm::OplusScratch>(
        grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
        domain_->Lat1());
    b.n2d = std::make_unique<tiegcm::MinorSpeciesData>(
        grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
        domain_->Lat1());
    b.n4s = std::make_unique<tiegcm::MinorSpeciesData>(
        grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
        domain_->Lat1());
    b.no = std::make_unique<tiegcm::MinorSpeciesData>(
        grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
        domain_->Lat1());
    b.ar = std::make_unique<tiegcm::MinorSpeciesData>(
        grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
        domain_->Lat1());
    b.minor_scratch = std::make_unique<tiegcm::MinorScratch>(
        grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
        domain_->Lat1());
    b.fs = std::make_unique<tiegcm::MajorChemistry>(
        grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
        domain_->Lat1());
    b.major = std::make_unique<tiegcm::MajorSpeciesScratch>(
        grid, domain_->Lon0(), domain_->Lon1(), domain_->Lat0(),
        domain_->Lat1());
    auto read = tiegcm::ReadSource(
        input_.source.file, input_.source.start, input_.physics, grid, *domain_,
        b.state.get(),
        tiegcm::SourceBoundaries{&b.work->tlbc, &b.work->ulbc, &b.work->vlbc,
                                 &b.work->tlbc_nm, &b.work->ulbc_nm,
                                 &b.work->vlbc_nm});
    EXPECT_TRUE(read.has_value()) << read.error();
    SeedNewBoundary(b.work.get());
    return b;
  };

  // Copy a probe slice (interior points of tn/o2/o1/un/vn) at each write to
  // prove step 2 **actually** evolved and frame 0 echoes the unmodified source.
  // If wiring caused step 2 to repeat step 1, bitwise parity would still pass
  // while this probe would immediately show identical frames.
  constexpr std::array<const char* const, 5> kProbeName = {"tn", "o2", "o1",
                                                           "un", "vn"};
  auto probe = [&](const tiegcm::State& s, int level) {
    std::vector<double> out;
    const std::vector<const tiegcm::Field<4>*> fields = {&s.tn, &s.o2, &s.o1,
                                                         &s.un, &s.vn};
    for (const tiegcm::Field<4>* f : fields) {
      for (int j = domain_->Lat0(); j <= domain_->Lat1(); ++j) {
        for (int i = domain_->Lon0(); i <= domain_->Lon1(); ++i) {
          for (int k = 1; k <= grid.Nlevp1(); ++k) {
            out.push_back((*f)(k, i, j, level));
          }
        }
      }
    }
    return out;
  };

  // ---- Path A: RunTimeLoop + TemperatureHooks (production wiring) ----
  Bundle loop_side = make_bundle();
  tiegcm::TemperatureStepConfig tconfig;
  tconfig.constants = &constants;
  tconfig.grid = &grid;
  tconfig.domain = &*domain_;
  tconfig.ntask_lon = ntask_lon_;
  tconfig.ntask_lat = ntask_lat_;
  tconfig.year = input_.calendar.start_year;
  tconfig.f107 = input_.forcing.f107;
  tconfig.f107a = input_.forcing.f107a;
  tconfig.ionosphere = input_.ionosphere;
  tconfig.nstep_sub = input_.nstep_sub;
  tconfig.oplus_scratch = loop_side.oplus.get();
  tconfig.oplus_magnetic = &oplus_field;
  tconfig.physics = input_.physics;
  // Degraded config: these two switches and helium are not wired yet, and the
  // orchestrator rejects them rather than silently skipping (doc 20 §6.21).
  // Source history uses dynamo=1; run under §3's degraded config here.
  tconfig.physics.dynamo = false;
  tconfig.physics.aurora = false;
  tconfig.physics.calc_helium = false;
  tconfig.work = loop_side.work.get();
  tconfig.magnetic = &*magnetic;
  tconfig.minor_n2d = loop_side.n2d.get();
  tconfig.minor_n4s = loop_side.n4s.get();
  tconfig.minor_no = loop_side.no.get();
  tconfig.minor_ar = loop_side.ar.get();
  tconfig.minor_scratch = loop_side.minor_scratch.get();
  tconfig.o2o_fs = loop_side.fs.get();
  tconfig.major_scratch = loop_side.major.get();

  // Replace the write hook with a spy: this test skips io (WP6-2) but **must**
  // verify when and with which time level the loop calls it. Fortran's rule
  // (advance.F:143-144) says: "Source was read into data(:,:,:,itp), and output
  // always writes from data(:,:,:,itc), so swap indices to echo itp source data"
  // — i.e., (1) output always reads itc, and (2) echoing the source frame is
  // done via swap -> write -> swap back (advance.F:145-147, 178-181). C++ avoids
  // that swap trick: ReadSource fills itp, so echo reads itp and step frames
  // read itc. The assertions below pin this contract.
  tiegcm::LoopHooks hooks = tiegcm::TemperatureHooks(tconfig);
  struct Frame {
    int istep = 0;
    int level = 0;
    std::vector<double> values;
  };
  std::vector<Frame> frames;
  hooks.write =
      [&](int istep, tiegcm::ModelTime, int level,
          const tiegcm::WriteDecision& due,
          const tiegcm::State& state) -> std::expected<void, std::string> {
    frames.push_back({istep, level, probe(state, level)});
    EXPECT_TRUE(due.primary) << "第 " << istep << " 次回调没带主历史标记";
    EXPECT_FALSE(due.secondary) << "第 " << istep << " 次回调不该写次历史";
    // Echo frame reads itp; step frames read itc (the just-written level before SwapTime).
    EXPECT_EQ(level, istep == 0 ? state.itp : state.itc)
        << "第 " << istep
        << " 次写出的时间层与 Fortran 的口径不同（见本段注释）";
    return {};
  };

  tiegcm::TimeLoop loop;
  loop.start = input_.source.start;
  loop.step_seconds = input_.step_seconds;
  loop.nstep = 2;
  loop.echo_source = true;
  // Due on every step: interval == step, stop covers 2 steps. No actual file
  // is written; the spy hook above intercepts writes.
  loop.primary.series.push_back(
      {loop.start, tiegcm::AddSeconds(loop.start, 2 * loop.step_seconds),
       tiegcm::ModelTime{0, 0, 0, loop.step_seconds}});
  loop.primary.output = "wp6_two_step_probe.nc";
  // Echo frame must match the source itself: snapshot itp before running.
  const std::vector<double> source_frame =
      probe(*loop_side.state, loop_side.state->itp);
  auto ran = tiegcm::RunTimeLoop(loop, loop_side.state.get(), hooks);
  // This is the core check: until all seven scratch forwardings were wired,
  // this returned an error (doc 21 §7 item 8), pinning wiring readiness.
  ASSERT_TRUE(ran.has_value()) << ran.error();
  // Three frames: frame 0 source echo + one frame per step. Return value records **write** times, not step count.
  ASSERT_EQ(ran->size(), 3u);
  ASSERT_EQ(frames.size(), 3u) << "写出回调的次数与到点记录不符";
  EXPECT_EQ(frames[0].istep, 0);
  EXPECT_EQ(frames[1].istep, 1);
  EXPECT_EQ(frames[2].istep, 2);

  // ---- Path B: Two manual AdvanceDynamics calls with SwapTime + FillHalos ----
  // Order matches loop.cc:71-102: advance -> SwapTime(itp/itc) -> FillHalos on
  // new itp (write omitted as neither path runs it). Missing one causes stale halos.
  Bundle direct_side = make_bundle();
  tiegcm::DynamicsStepConfig dconfig;
  dconfig.constants = &constants;
  dconfig.grid = &grid;
  dconfig.domain = &*domain_;
  dconfig.ntask_lon = ntask_lon_;
  dconfig.ntask_lat = ntask_lat_;
  dconfig.year = input_.calendar.start_year;
  dconfig.f107 = input_.forcing.f107;
  dconfig.f107a = input_.forcing.f107a;
  dconfig.ionosphere = input_.ionosphere;
  dconfig.nstep_sub = input_.nstep_sub;
  dconfig.oplus_scratch = direct_side.oplus.get();
  dconfig.oplus_magnetic = &oplus_field;
  dconfig.physics = tconfig.physics;
  dconfig.work = direct_side.work.get();
  dconfig.magnetic = &*magnetic;
  dconfig.minor_n2d = direct_side.n2d.get();
  dconfig.minor_n4s = direct_side.n4s.get();
  dconfig.minor_no = direct_side.no.get();
  dconfig.minor_ar = direct_side.ar.get();
  dconfig.minor_scratch = direct_side.minor_scratch.get();
  dconfig.o2o_fs = direct_side.fs.get();
  dconfig.major_scratch = direct_side.major.get();

  for (int istep = 1; istep <= 2; ++istep) {
    const tiegcm::ModelTime when =
        tiegcm::AddSeconds(loop.start, istep * loop.step_seconds);
    dconfig.day = when.day;
    auto advanced =
        tiegcm::AdvanceDynamics(dconfig, when, direct_side.state.get());
    ASSERT_TRUE(advanced.has_value())
        << "第 " << istep << " 步：" << advanced.error();
    direct_side.state->SwapTime();
    auto haloed = tiegcm::FillHalos(grid, *domain_, ntask_lon_, ntask_lat_,
                                    direct_side.state.get());
    ASSERT_TRUE(haloed.has_value()) << haloed.error();
  }

  // ---- Bitwise comparison of final states (both time levels, including halos) ----
  using Member = tiegcm::Field<4> tiegcm::State::*;
  const std::vector<std::pair<const char*, Member>> members = {
      {"tn", &tiegcm::State::tn},
      {"un", &tiegcm::State::un},
      {"vn", &tiegcm::State::vn},
      {"o2", &tiegcm::State::o2},
      {"o1", &tiegcm::State::o1},
      {"he", &tiegcm::State::he},
      {"op", &tiegcm::State::op},
      {"n2d", &tiegcm::State::n2d},
      {"n4s", &tiegcm::State::n4s},
      {"no", &tiegcm::State::no},
      {"ar", &tiegcm::State::ar},
      {"ti", &tiegcm::State::ti},
      {"te", &tiegcm::State::te},
      {"ne", &tiegcm::State::ne},
      {"omega", &tiegcm::State::omega},
      {"o2p", &tiegcm::State::o2p},
      {"z", &tiegcm::State::z},
      {"poten", &tiegcm::State::poten},
      {"tn_nm", &tiegcm::State::tn_nm},
      {"un_nm", &tiegcm::State::un_nm},
      {"vn_nm", &tiegcm::State::vn_nm},
      {"o2_nm", &tiegcm::State::o2_nm},
      {"o1_nm", &tiegcm::State::o1_nm},
      {"he_nm", &tiegcm::State::he_nm},
      {"op_nm", &tiegcm::State::op_nm},
      {"n2d_nm", &tiegcm::State::n2d_nm},
      {"n4s_nm", &tiegcm::State::n4s_nm},
      {"no_nm", &tiegcm::State::no_nm},
      {"ar_nm", &tiegcm::State::ar_nm},
      {"mbar", &tiegcm::State::mbar},
      {"barm", &tiegcm::State::barm},
      {"xnmbar", &tiegcm::State::xnmbar},
      {"xnmbari", &tiegcm::State::xnmbari},
      {"scht", &tiegcm::State::scht},
      {"schti", &tiegcm::State::schti},
      {"vc", &tiegcm::State::vc},
  };
  EXPECT_EQ(members.size(), 36u);
  for (const auto& [name, member] : members) {
    ExpectBitwiseEqual(name, (loop_side.state.get()->*member),
                       (direct_side.state.get()->*member));
  }
  EXPECT_EQ(loop_side.state->itp, direct_side.state->itp);
  EXPECT_EQ(loop_side.state->itc, direct_side.state->itc);

  // Frame 0 must be the source itself: echo reads the ReadSource level and its
  // contents must stay untouched across both steps (not overwritten in place).
  EXPECT_EQ(frames[0].values, source_frame) << "第 0 帧回显的不是源场";

  // Non-triviality: step 2 must differ from step 1. Bitwise parity alone would
  // pass if both paths stalled and repeated step 1; this rules that out.
  ASSERT_EQ(frames[1].values.size(), frames[2].values.size());
  ASSERT_FALSE(frames[1].values.empty());
  std::size_t moved = 0;
  for (std::size_t n = 0; n < frames[1].values.size(); ++n) {
    moved += (frames[1].values[n] != frames[2].values[n]) ? 1u : 0u;
  }
  EXPECT_GT(moved, 0u)
      << "第二步与第一步逐点相同 ⇒ 主循环把同一步跑了两遍而时间层没换";
  // All five probe fields must move individually; checking only the aggregate
  // would miss "only tn moves while composition repeats" (comp/minor failing to
  // receive step 1's output in step 2).
  const std::size_t per_field = frames[1].values.size() / kProbeName.size();
  ASSERT_EQ(per_field * kProbeName.size(), frames[1].values.size());
  for (std::size_t f = 0; f < kProbeName.size(); ++f) {
    std::size_t field_moved = 0;
    for (std::size_t n = 0; n < per_field; ++n) {
      field_moved += (frames[1].values[f * per_field + n] !=
                      frames[2].values[f * per_field + n])
                         ? 1u
                         : 0u;
    }
    EXPECT_GT(field_moved, 0u) << kProbeName[f] << " 在第二步一位没动";
  }
}

// settei.F:445 subtracts (Q1+Q2)*10 from rhs; 539-541 scales electron/neutral
// loss by exp(-7.54e-4*(te-500)) when te>500 and Q2>0. Both are no-ops at Q=0.
TEST(ElectronTemperature, TurbulentHeatingUsesQ1Q2) {
  tiegcm::GridSpec spec;
  spec.dlat_deg = 5;
  spec.dlon_deg = 5;
  spec.dlev = 0.5;
  spec.zibot = -7;
  spec.zitop = 7;
  spec.nres_grid = 5;
  auto grid = tiegcm::Grid::FromSpec(spec);
  ASSERT_TRUE(grid.has_value()) << grid.error();
  const int lon0 = 1;
  const int lon1 = grid->Nlonp4();
  const int lat = 10;
  tiegcm::State off(*grid, lon0, lon1, lat, lat);
  tiegcm::State on(*grid, lon0, lon1, lat, lat);
  tiegcm::State zero(*grid, lon0, lon1, lat, lat);
  tiegcm::ThermalWorkspace work_off(*grid, lon0, lon1, lat, lat);
  tiegcm::ThermalWorkspace work_on(*grid, lon0, lon1, lat, lat);
  tiegcm::ThermalWorkspace work_zero(*grid, lon0, lon1, lat, lat);
  tiegcm::OplusMagnetic magnetic(*grid);
  const auto fill = [&](tiegcm::State* state, tiegcm::ThermalWorkspace* work,
                        double q1, double q2) {
    for (int i = lon0; i <= lon1; ++i) {
      magnetic.rlatm(i, lat) = 0.2;
      magnetic.dipmag(i, lat) = 0.4;
      work->tlbc(i, lat) = 800.0;
      work->chi(i, lat) = 0.0;
      for (int k = 1; k <= grid->Nlevp1(); ++k) {
        for (int level = 0; level <= 1; ++level) {
          state->tn(k, i, lat, level) = 800.0;
          state->te(k, i, lat, level) = 900.0;
          state->ti(k, i, lat, level) = 850.0;
          state->o2(k, i, lat, level) = 0.2;
          state->o1(k, i, lat, level) = 0.2;
          state->he(k, i, lat, level) = 1.0e-6;
          state->ne(k, i, lat, level) = 1.0e5;
          state->op(k, i, lat, level) = 1.0e5;
          state->o2p(k, i, lat, level) = 1.0e3;
          state->xnmbar(k, i, lat, level) = 1.0e11;
          state->xnmbari(k, i, lat, level) = 1.0e11;
          state->scht(k, i, lat, level) = 1.0e6;
          state->schti(k, i, lat, level) = 1.0e6;
        }
        state->n2(k, i, lat) = 0.6;
        state->nplus(k, i, lat) = 1.0e2;
        state->n2p(k, i, lat) = 1.0e2;
        state->nop(k, i, lat) = 1.0e2;
        state->q1(k, i, lat) = q1;
        state->q2(k, i, lat) = q2;
      }
    }
  };
  fill(&off, &work_off, 0.0, 0.0);
  fill(&on, &work_on, 1.0e-6, 2.0e-6);
  fill(&zero, &work_zero, 0.0, 0.0);
  const tiegcm::DerivedConstants constants(*grid, 60, 0);
  tiegcm::ElectronTemperatureConfig base{150.0, 6, 10000.0, 10000.0, false};
  tiegcm::ElectronTemperatureConfig heated = base;
  heated.et = true;
  const auto solve = [&](tiegcm::ElectronTemperatureConfig config,
                         tiegcm::State* state, tiegcm::ThermalWorkspace* work) {
    tiegcm::SolveElectronTemperature(
        constants, *state, state->itp, state->itc, magnetic, config, 1,
        grid->Nlevp1(), lon0, lon1, lat, lat, grid->Nlonp4(), work, state);
  };
  solve(base, &off, &work_off);
  solve(heated, &on, &work_on);
  solve(heated, &zero, &work_zero);
  const int i = 10;
  const int k = 8;
  EXPECT_DOUBLE_EQ(zero.te(k, i, lat, zero.itc), off.te(k, i, lat, off.itc));
  EXPECT_NE(on.te(k, i, lat, on.itc), off.te(k, i, lat, off.itc));
  EXPECT_TRUE(std::isfinite(on.te(k, i, lat, on.itc)));
}

}  // namespace

// Daily eddy diffusivity table for eddy_dif=1 (cons.F:208-235). Expected k=1
// values are hardcoded from an independent Python implementation (float64,
// identical evaluation order); EXPECT_DOUBLE_EQ allows 1 ULP for libm sin/cos
// differences (doc 21 §5 item 3).
TEST_F(NeutralSourceStepTest,
       EddyDiffusivityDay81RowMatchesIndependentComputation) {
  const tiegcm::DerivedConstants constants(input_.grid, input_.step_seconds, 1);
  // 9-coefficient Fourier series at k=1 (days 1, 81, 365).
  EXPECT_DOUBLE_EQ(constants.Dift(1, 1), 3.823e-06);
  EXPECT_DOUBLE_EQ(constants.Dift(1, 81), 1.6676130151927258e-06);
  EXPECT_DOUBLE_EQ(constants.Dift(1, 365), 3.763884032748744e-06);
  // Per-level expdz scaling: adjacent level ratio equals exp(-dz).
  const double expdz = std::exp(-1.0 * 0.25);
  EXPECT_DOUBLE_EQ(constants.Dift(2, 81) / constants.Dift(1, 81), expdz);
  // Top-level xmue takes difk(nlev) (same form for eddy=1 and eddy=0).
  EXPECT_DOUBLE_EQ(constants.Xmue(input_.grid.Nlev() + 1, 81),
                   constants.Dift(input_.grid.Nlev(), 81));
  // With eddy_dif=0, all days are bitwise identical (constant profile) and k=1 is always 5.0e-6.
  const tiegcm::DerivedConstants flat(input_.grid, input_.step_seconds, 0);
  EXPECT_EQ(std::bit_cast<std::uint64_t>(flat.Dift(3, 81)),
            std::bit_cast<std::uint64_t>(flat.Dift(3, 200)));
  EXPECT_EQ(std::bit_cast<std::uint64_t>(flat.Dift(1, 1)),
            std::bit_cast<std::uint64_t>(5.0e-6));
  EXPECT_EQ(std::bit_cast<std::uint64_t>(flat.Dift(1, 366)),
            std::bit_cast<std::uint64_t>(5.0e-6));
}
