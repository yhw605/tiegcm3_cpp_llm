// Unit tests for oplus (WP3-4a). Pointwise parity against Fortran lives in
// test_fortran_reference; this file covers what parity tests cannot catch:
// the index ranges and write-back levels of each of the six subroutines,
// folding of the two boundary conditions, Shapiro scaling with sub-step count,
// consistency between the tridiagonal solution and its coefficients, and the
// namelist gates that skip an entire block when a single key is missing.
//
// The grid is the coarse 5°x5°x0.5 grid from test_driver (square cells are
// asserted as a precondition in Bdotdh), with the eight magnetic fields
// filled using distinct analytic constants. Because oplus loops cross
// latitude bands (bdotdh needs i±1/lat±1, smooth needs lat±2 and i±2), we
// cannot slice a narrow band as in elden, but the coarse grid keeps one
// workspace at only 0.7 MB. Cross-decomposition consistency is checked directly
// by GlobalSumsMatchTheSerialRun (np=1 writes the reference, np=16 reads it
// back); the end-to-end np16 entry remains DynamicsEntryMatchesTheTwoDirectCalls
// in test_temperature.
#include <gtest/gtest.h>
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "constants.h"
#include "domain.h"
#include "grid.h"
#include "oplus.h"
#include "state.h"
#include "test_data.h"
#include "workspace.h"

namespace {

using tiegcm::DerivedConstants;
using tiegcm::Domain;
using tiegcm::Grid;
using tiegcm::GridSpec;
using tiegcm::IonosphereSpec;
using tiegcm::OplusEnvironment;
using tiegcm::OplusMagnetic;
using tiegcm::OplusScratch;
using tiegcm::State;
using tiegcm::ThermalWorkspace;

// Proton mass from oplus.F:22 and constants from cons.F, duplicated here in the test.
constexpr double kMp = 1.6726e-24;
constexpr double kBoltz = 1.38e-16;
constexpr double kRmassOp = 16.0;

// Every input value read by oplus in the analytic configuration, chosen so that
// all four collision terms, top/bottom BCs, and day/night criteria are
// distinguishable while sqrt and log10 at tr=100 are exact integers.
constexpr double kTn = 100.0;  // -> tr = 0.5(tn+ti) = 100
constexpr double kTi = 100.0;
constexpr double kTe = 3100.0;  // -> tp = 0.5(te+ti) = 1600
constexpr double kTp = 0.5 * (kTe + kTi);
constexpr double kXnmbar = 1.0;
constexpr double kO2 = 0.32;    // -> o2_cm3 = 1.0e-2
constexpr double kO1 = 0.16;    // -> o1_cm3 = 1.0e-2
constexpr double kHe = 0.40;    // -> he_cm3 = 1.0e-1
constexpr double kN2 = 0.28;    // -> n2_cm3 = 1.0e-2
constexpr double kN2d = 0.014;  // -> n2d_cm3 = 1.0e-3
constexpr double kUn = 100.0;
constexpr double kVn = 50.0;
constexpr double kOmega = 1.0;
constexpr double kScht = 5.0e6;
constexpr double kNe = 1.0e5;
constexpr double kBx = 2.0;
constexpr double kBy = -3.0;
constexpr double kBz = 0.5;
constexpr double kBmod2 = 0.6;
constexpr double kRlatmDeg = 25.0;  // -> a = 0.5(1-cos(90°)) = 0.5, exact midpoint
constexpr double kDipDeg = 30.0;
constexpr double kSndec = 0.6;
constexpr double kCsdec = 0.8;
constexpr double kColfac = 1.5;

// Radian value of the 25° magnetic latitude in the magnetic field, and the analytic transition value at oplus.F:284.
[[nodiscard]] constexpr double RlatmRad() { return kRlatmDeg * M_PI / 180.0; }
[[nodiscard]] constexpr double FluxRamp() {
  return 0.5 * (1.0 - std::cos(RlatmRad() * 6.0 - M_PI / 3.0));
}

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

class OplusTest : public ::testing::Test {
 protected:
  void SetUp() override {
    grid_ = CoarseGrid();
    constants_ = std::make_unique<DerivedConstants>(grid_, 30, 0);
    int size = 1;
    int rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    size_ = size;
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
    nlonp4_ = grid_.Nlonp4();
    // The tridiagonal solver skips the four periodic columns at both *global* ends, so clip the check window to this subdomain.
    solve_first_ = std::max(3, lon0_);
    solve_last_ = std::min(lon1_, nlonp4_ - 2);
    // Pointwise probe sits at the midpoint of interior columns/rows, in-bounds for both np=1 and np=16.
    probe_i_ = (lon0_ + lon1_) / 2;
    probe_j_ = (lat0_ + lat1_) / 2;
    state_ = std::make_unique<State>(grid_, lon0_, lon1_, lat0_, lat1_);
    work_ =
        std::make_unique<ThermalWorkspace>(grid_, lon0_, lon1_, lat0_, lat1_);
    scratch_ =
        std::make_unique<OplusScratch>(grid_, lon0_, lon1_, lat0_, lat1_);
    magnetic_ = std::make_unique<OplusMagnetic>(grid_);
    ASSERT_GT(nlev_, 4);
    ASSERT_GT(solve_last_, solve_first_);
    // Sampling columns for periodic wrap: for np=1, columns 1,2 copy
    // nlon+1,nlon+2 and columns nlonp4-1,nlonp4 copy 3,4 (mpi.F:2940-2947).
    // For np>1 these pairs cross task boundaries, so check only on np=1.
    inner_first_ = nlonp4_ - 3;
    inner_second_ = nlonp4_ - 2;
  }

  // env is a reference aggregate assembled on the fly for the two test knobs (sub-steps and the seven namelist keys).
  [[nodiscard]] OplusEnvironment Env(const int nstep_sub = 1,
                                     const IonosphereSpec& spec = {}) const {
    return {*constants_, grid_,     *domain_, ntask_lon_,
            ntask_lat_,  nstep_sub, spec};
  }

  // Populate all fields read by oplus with the analytic values above, including
  // halos and both time levels. Number densities vary linearly with k (tp is
  // flat, so top-level extrapolation and djint ±1 shifts remain active), and
  // winds and omega also vary with k so any k-indexing bug is exposed.
  //
  // xnmbar_scale is the total number density (cm^-3). Closed-form tests use 1
  // to get clean integers; realistic-magnitude tests (global reduction) scale
  // to ~1e11, otherwise vni is 10 orders of magnitude too small and ambipolar
  // diffusion D reaches 1e17 cm^2/s, breaking diagonal dominance so the
  // tridiagonal solution blows up by ~10^10 per sub-step.
  void FillAnalyticState(const double xnmbar_scale = kXnmbar) {
    for (int t = 0; t < 2; ++t) {
      for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
        for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
          for (int k = 1; k <= nlev_; ++k) {
            state_->tn(k, i, j, t) = kTn;
            state_->ti(k, i, j, t) = kTi;
            state_->te(k, i, j, t) = kTe;
            state_->o2(k, i, j, t) = kO2;
            state_->o1(k, i, j, t) = kO1;
            state_->he(k, i, j, t) = kHe;
            state_->n2d(k, i, j, t) = kN2d;
            state_->xnmbar(k, i, j, t) = xnmbar_scale * (1.0 + 0.001 * k);
            state_->ne(k, i, j, t) = kNe;
            state_->un(k, i, j, t) = kUn;
            state_->vn(k, i, j, t) = kVn;
            state_->omega(k, i, j, t) = kOmega * k;
            state_->scht(k, i, j, t) = kScht;
          }
        }
      }
    }
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        for (int k = 1; k <= nlev_; ++k) {
          state_->n2(k, i, j) = kN2;
          // ui/vi/wi come from ionvel and are identically 0 when E=0; explicitly
          // zero them here so reading uninitialized ui/vi halo garbage is caught.
          state_->ui(k, i, j) = 0.0;
          state_->vi(k, i, j) = 0.0;
          state_->wi(k, i, j) = 0.0;
        }
      }
    }
  }

  // Same shape as production: magdyn derived fields cover the *whole globe* on
  // every task (Fortran magfield_module arrays are (nlonp4,-1:nlat+2)), so fill
  // the full grid rather than only local columns -- for np>1, oplus reads neighbor bx/by.
  void FillMagnetic(const double bx, const double by, const double bz,
                    const double bmod2, const double rlatm_deg,
                    const double dip_deg) {
    for (int j = -1; j <= grid_.Nlat() + 2; ++j) {
      for (int i = 1; i <= nlonp4_; ++i) {
        magnetic_->bx(i, j) = bx;
        magnetic_->by(i, j) = by;
        magnetic_->bz(i, j) = bz;
        magnetic_->bmod2(i, j) = bmod2;
        if (j >= 1 && j <= grid_.Nlat()) {
          magnetic_->rlatm(i, j) = rlatm_deg * M_PI / 180.0;
          magnetic_->dipmag(i, j) = dip_deg * M_PI / 180.0;
          magnetic_->sndec(i, j) = kSndec;
          magnetic_->csdec(i, j) = kCsdec;
        }
      }
    }
  }

  // Photoionization and chemical rates: linear in k to separate 0.5*(q(k)+q(k+1))
  // from taking q(k) alone. chi is also defaulted here (dayside 30°, taking the
  // 2e8 branch of opflux) -- it is a Chapman workspace field read by oplus only on
  // interior columns, which would otherwise contain uninitialized memory.
  // PrepFluxUsesMagneticLatitudeAndSolarZenith overrides it per case.
  void FillSources() {
    for (int j = lat0_; j <= lat1_; ++j) {
      for (int i = lon0_; i <= lon1_; ++i) {
        work_->chi(i, j) = 30.0 * constants_->Dtr();
        for (int k = 1; k <= nlev_; ++k) {
          work_->qop(k, i, j) = 10.0 * k;
          work_->qop2p(k, i, j) = 3.0 * k;
          work_->qop2d(k, i, j) = 5.0 * k;
          work_->rk1(k, i, j) = 1.7e-10;
          work_->rk2(k, i, j) = 1.8e-10;
          work_->rk19(k, i, j) = 1.9e-7;
          work_->rk20(k, i, j) = 2.0e-7;
          work_->rk25(k, i, j) = 2.5e-11;
        }
      }
    }
  }

  // Analytic sub-step state profiles: op_sub is linear in k and optm1_sub is
  // 0.5*op_sub + constant, making tridiagonal solve, top extrapolation, and time smoothing distinguishable.
  void FillSubStepState(const double op_slope, const double op_base) {
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        for (int k = 1; k <= nlev_; ++k) {
          const double op = op_base + op_slope * k;
          scratch_->op_sub(k, i, j) = op;
          scratch_->optm1_sub(k, i, j) = 0.5 * op + 3.0;
        }
      }
    }
  }

  // For fields written only on interior columns: pre-fill halo columns with a sentinel value that must remain untouched.
  void PoisonColumnHalo(tiegcm::Field<3>* field) const {
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        if (i >= lon0_ && i <= lon1_) {
          continue;
        }
        for (int k = 1; k <= nlev_; ++k) {
          (*field)(k, i, j) = kUntouched;
        }
      }
    }
  }

  static constexpr double kUntouched = 1.2345e77;

  Grid grid_;
  std::unique_ptr<DerivedConstants> constants_;
  std::optional<Domain> domain_;
  int lon0_ = 1, lon1_ = 1, lat0_ = 1, lat1_ = 1, nlev_ = 0, nlonp4_ = 0;
  int inner_first_ = 0, inner_second_ = 0;
  int solve_first_ = 3, solve_last_ = 3, probe_i_ = 5, probe_j_ = 10;
  int ntask_lon_ = 1, ntask_lat_ = 1, size_ = 1;
  std::unique_ptr<State> state_;
  std::unique_ptr<ThermalWorkspace> work_;
  std::unique_ptr<OplusScratch> scratch_;
  std::unique_ptr<OplusMagnetic> magnetic_;
};

// The two directions of bdotdh (oplus.F:1069) must act independently: given a
// field linear in longitude and constant in latitude, only the bx/dlamda term
// appears; vice versa, only the by/dphi term appears. Expectations are written
// as literals so swapping bx/by or omitting cos(lat)/re fails immediately.
// **Swapping dlamda/dphi is not caught directly**: the assertion below pins why.
TEST_F(OplusTest, BdotdhSeparatesTheTwoDerivatives) {
  // dphi = pi/nlat and dlamda = 2*pi/nlon (cons.F:273/279), while this grid only
  // allows dlon_deg == dlat_deg (grid.cc:109), i.e., nlon = 2*nlat => both
  // spacings are bit-identical. Swapping the two denominators is thus an identity
  // here, not a test blind spot. This assertion guards the precondition itself:
  // if non-square grids are ever enabled, it fires first so expectations and
  // mutant coverage can be updated.
  ASSERT_DOUBLE_EQ(constants_->Dlamda(), constants_->Dphi())
      << "网格不再强制 nlon=2·nlat：本用例的两个分母不再恒等，需要重写期望值";
  const auto env = Env();
  FillMagnetic(kBx, kBy, kBz, kBmod2, kRlatmDeg, kDipDeg);
  const double dlamda = constants_->Dlamda();
  const double dphi = constants_->Dphi();
  const double re = constants_->Re();

  tiegcm::Field<3> phij({1, lon0_ - 2, lat0_ - 2},
                        {nlev_, lon1_ + 2, lat1_ + 2});
  for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
    for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        phij(k, i, j) = 4.0 * i;
      }
    }
  }
  tiegcm::Field<3> ans({1, lon0_, lat0_}, {nlev_, lon1_, lat1_});
  Bdotdh(env, *magnetic_, phij, &ans, 1.0);
  for (int j = lat0_; j <= lat1_; ++j) {
    // Central difference (4(i+1) - 4(i-1)) = 8; divided by 2*dlamda gives 4/dlamda, independent of k and j.
    const double want = kBx * (4.0 / dlamda) / constants_->Cs(j) / re;
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        ASSERT_DOUBLE_EQ(ans(k, i, j), want)
            << "@(k,i,j)=" << k << ',' << i << ',' << j;
      }
    }
  }

  // Switch to latitude direction: result must be independent of i, with denominator dphi instead of dlamda.
  for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
    for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        phij(k, i, j) = 4.0 * j;
      }
    }
  }
  Bdotdh(env, *magnetic_, phij, &ans, 1.0);
  for (int j = lat0_; j <= lat1_; ++j) {
    const double want = kBy * (4.0 / dphi) / re;
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        ASSERT_DOUBLE_EQ(ans(k, i, j), want)
            << "@(k,i,j)=" << k << ',' << i << ',' << j;
      }
    }
  }

  // Constant field must yield 0 in both directions (a flat potential produces no divergence).
  phij.Fill(7.5);
  Bdotdh(env, *magnetic_, phij, &ans, 1.0);
  for (int j = lat0_; j <= lat1_; ++j) {
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        ASSERT_DOUBLE_EQ(ans(k, i, j), 0.0);
      }
    }
  }

  // scale=2 corresponds to the 2.*tpop argument at oplus.F:818. Multiplying by a
  // power of 2 scales every intermediate exactly, so the result must be bitwise double scale=1.
  for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
    for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        phij(k, i, j) = 4.0 * i + 5.0 * j;
      }
    }
  }
  Bdotdh(env, *magnetic_, phij, &ans, 1.0);
  tiegcm::Field<3> doubled(ans.Origin(), {nlev_, lon1_, lat1_});
  Bdotdh(env, *magnetic_, phij, &doubled, 2.0);
  for (int j = lat0_; j <= lat1_; ++j) {
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        ASSERT_DOUBLE_EQ(doubled(k, i, j), 2.0 * ans(k, i, j));
      }
    }
  }
}

// opflux (oplus.F:277-301): magnetic latitude controls magnitude and solar zenith
// angle controls sign, each with full-on/full-off plateaus and a cosine ramp
// in between. Seven test cases with literal expectations.
TEST_F(OplusTest, PrepFluxUsesMagneticLatitudeAndSolarZenith) {
  auto spec = IonosphereSpec();
  const auto env = Env(1, spec);
  FillAnalyticState();
  FillSources();
  const double dtr = constants_->Dtr();

  struct Case {
    double rlatm_deg;
    double chi_deg;
    double want;  // expected opflux
    double tol;   // nonzero only on cosine-transition cases; see comments below
  };
  const std::vector<Case> cases = {
      // |rlatm|>=40° full on; chi<=80° dayside 2e8. Both branches assign literals -> bit-exact.
      {50.0, 30.0, 2.0e8, 0.0},
      // Same magnetic latitude, chi>=100° flips to nightside -2e8.
      {50.0, 110.0, -2.0e8, 0.0},
      // |rlatm|<=10° full off: 0 on both day and night sides.
      {5.0, 30.0, 0.0, 0.0},
      {-5.0, 110.0, 0.0, 0.0},
      // 25° sits at the midpoint of the transition band: 0.5(1-cos(6*25°-60°)) = 0.5(1-cos 90°) = 0.5.
      // Because 6*25°-60° is formed by subtracting two radian conversions, cos residual scaled by 1e8 is ~3e-8.
      {25.0, 30.0, 1.0e8, 1.0e-6},
      // Same magnetic latitude in the Southern Hemisphere, same sign (uses |rlatm|).
      {-25.0, 110.0, -1.0e8, 1.0e-6},
      // chi in 80..100 uses cosine transition: chi=90° -> 0.5(0+4e8*cos(810°)), mathematically 0;
      // numerically 9*(90°*dtr) differs from 4.5*pi by 3.3e-16, giving ~1e-7 residual when multiplied by 2e8.
      {50.0, 90.0, 0.0, 1.0e-6},
  };
  for (std::size_t n = 0; n < cases.size(); ++n) {
    SCOPED_TRACE("case " + std::to_string(n));
    FillMagnetic(kBx, kBy, kBz, kBmod2, cases[n].rlatm_deg, kDipDeg);
    for (int j = lat0_; j <= lat1_; ++j) {
      for (int i = lon0_; i <= lon1_; ++i) {
        work_->chi(i, j) = cases[n].chi_deg * dtr;
      }
    }
    PrepOplus(env, *magnetic_, *work_, scratch_.get(), state_.get());
    for (int j = lat0_; j <= lat1_; ++j) {
      for (int i = lon0_; i <= lon1_; ++i) {
        ASSERT_NEAR(scratch_->opflux(i, j), cases[n].want, cases[n].tol)
            << "@(i,j)=" << i << ',' << j;
      }
    }
  }
}

// divB (oplus.F:313-325): when bx=by=0 and bz is constant, only 2*Bz/R remains.
// Periodic columns skip central differences (lonbeg/lonend), and those four columns
// are copied from interior columns by mp_periodic_f2d -- if that copy were missed,
// columns 1,2 would stay at 0 and differ from the rest.
TEST_F(OplusTest, PrepDvbKeepsOnlyTwoBzOverReForAUniformField) {
  const auto env = Env();
  FillAnalyticState();
  FillSources();
  FillMagnetic(0.0, 0.0, kBz, kBmod2, kRlatmDeg, kDipDeg);
  PrepOplus(env, *magnetic_, *work_, scratch_.get(), state_.get());
  const double want = 2.0 * kBz / constants_->Re();
  for (int j = lat0_; j <= lat1_; ++j) {
    for (int i = lon0_; i <= lon1_; ++i) {
      ASSERT_DOUBLE_EQ(scratch_->dvb(i, j), want) << "@(i,j)=" << i << ',' << j;
    }
  }

  // Retain only the by term: with constant by along latitude, (cs(lat+1) - cs(lat-1))
  // uses the analytic magfield values; compute the matching expectation independently.
  for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
    for (int i = lon0_; i <= lon1_; ++i) {
      magnetic_->by(i, j) = 4.0;
      magnetic_->bz(i, j) = 0.0;
    }
  }
  PrepOplus(env, *magnetic_, *work_, scratch_.get(), state_.get());
  for (int j = lat0_; j <= lat1_; ++j) {
    const double re = constants_->Re();
    const double want_by =
        4.0 * (constants_->Cs(j + 1) - constants_->Cs(j - 1)) /
        (2.0 * constants_->Dphi()) / (re * constants_->Cs(j));
    for (int i = lon0_; i <= lon1_; ++i) {
      ASSERT_DOUBLE_EQ(scratch_->dvb(i, j), want_by)
          << "@(i,j)=" << i << ',' << j;
    }
  }
}

// Ambipolar diffusion coefficient (oplus.F:366-374): four collision terms with
// distinct rmassinv factors, plus sqrt(tr)*(1-0.064*log10(tr))^2*colfac on O.
// At tr=100 in the analytic config, sqrt=10 and log10=2 are integers, so expectations are exact.
TEST_F(OplusTest, PrepAmbipolarDiffusionMatchesCollisionFrequency) {
  const auto env = Env();
  FillAnalyticState();
  FillSources();
  FillMagnetic(kBx, kBy, kBz, kBmod2, kRlatmDeg, kDipDeg);
  PrepOplus(env, *magnetic_, *work_, scratch_.get(), state_.get());

  const double o2_cm3 = kXnmbar * kO2 / 32.0;
  const double o1_cm3 = kXnmbar * kO1 / 16.0;
  const double he_cm3 = kXnmbar * kHe / 4.0;
  const double n2_cm3 = kXnmbar * kN2 / 28.0;
  const double branch = 1.0 - 0.064 * 2.0;  // tr=100 -> log10=2
  const double vni =
      1.0e-10 * (6.64 * o2_cm3 + 1.32 * he_cm3 + 6.82 * n2_cm3 +
                 0.367 * o1_cm3 * 10.0 * branch * branch * kColfac);
  // xnmbar is linear in k, so cm3 densities are also linear in k; compute expectation at the same k.
  for (int j = lat0_; j <= lat1_; ++j) {
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        const double scale = 1.0 + 0.001 * k;
        const double want = kBoltz / (kMp * kRmassOp * vni * scale);
        ASSERT_NEAR(scratch_->dj(k, i, j), want, 1.0e-6 * std::abs(want))
            << "@(k,i,j)=" << k << ',' << i << ',' << j;
      }
    }
  }
  // dj must not be zero or negative: it is the denominator source for the whole diffusion chain.
  ASSERT_GT(vni, 0.0);
}

// colfac enters only through the O term (oplus.F:371). Setting o1=0 must make
// dj invariant to colfac; conversely, when o1>0 it must change. Together these pin any misplaced colfac.
TEST_F(OplusTest, PrepCollisionFactorEntersOnlyThroughAtomicOxygen) {
  auto spec = IonosphereSpec();
  spec.colfac = 4.5;
  const auto env = Env(1, spec);
  FillAnalyticState();
  FillSources();
  FillMagnetic(kBx, kBy, kBz, kBmod2, kRlatmDeg, kDipDeg);

  state_->o1.Fill(0.0);
  PrepOplus(env, *magnetic_, *work_, scratch_.get(), state_.get());
  const double without_o1 = scratch_->dj(20, probe_i_, probe_j_);
  // Above used colfac=4.5; if switching to 1.5 changes dj, colfac leaked into another term.
  auto spec_base = IonosphereSpec();
  const auto env_base = Env(1, spec_base);
  PrepOplus(env_base, *magnetic_, *work_, scratch_.get(), state_.get());
  EXPECT_DOUBLE_EQ(scratch_->dj(20, probe_i_, probe_j_), without_o1)
      << "o1=0 时 dj 还随 colfac 变，colfac 漏进了别的碰撞项";

  state_->o1.Fill(kO1);
  PrepOplus(env, *magnetic_, *work_, scratch_.get(), state_.get());
  const double with_o1_big = scratch_->dj(20, probe_i_, probe_j_);
  PrepOplus(env_base, *magnetic_, *work_, scratch_.get(), state_.get());
  const double with_o1_base = scratch_->dj(20, probe_i_, probe_j_);
  EXPECT_GT(with_o1_base, with_o1_big)
      << "colfac 增大时 dj 应该变小（碰撞更频繁），实测反向";
  EXPECT_LT(with_o1_big / with_o1_base, 0.99)
      << "colfac 的影响小得不像进了 O 项";
}

// OPDIFFCAP group (oplus.F:391-402): if any of the three keys is missing, the entire cap must be skipped.
TEST_F(OplusTest, PrepDiffusionCapNeedsAllThreeKeys) {
  FillAnalyticState();
  FillSources();
  FillMagnetic(kBx, kBy, kBz, kBmod2, kRlatmDeg, kDipDeg);

  auto uncapped = IonosphereSpec();
  const auto env_plain = Env(1, uncapped);
  PrepOplus(env_plain, *magnetic_, *work_, scratch_.get(), state_.get());
  std::vector<double> base(static_cast<std::size_t>(nlev_));
  for (int k = 1; k <= nlev_; ++k) {
    base[static_cast<std::size_t>(k - 1)] = scratch_->dj(k, probe_i_, probe_j_);
  }

  auto capped = IonosphereSpec();
  capped.opdiffcap = 1.0e17;
  capped.opdiffrate = 1.0;
  capped.opdifflev = 2.0e7;  // midpoint of zpmid so upper levels are actually capped
  // One key missing: dj must be bit-identical to the uncapped case.
  const std::vector<IonosphereSpec> missing_one = {
      [&] {
        auto s = capped;
        s.opdiffcap = 0.0;
        return s;
      }(),
      [&] {
        auto s = capped;
        s.opdiffrate = 0.0;
        return s;
      }(),
      [&] {
        auto s = capped;
        s.opdifflev = std::nullopt;
        return s;
      }(),
  };
  for (std::size_t n = 0; n < missing_one.size(); ++n) {
    SCOPED_TRACE("缺一个键 " + std::to_string(n));
    const auto env = Env(1, missing_one[n]);
    PrepOplus(env, *magnetic_, *work_, scratch_.get(), state_.get());
    for (int k = 1; k <= nlev_; ++k) {
      ASSERT_DOUBLE_EQ(scratch_->dj(k, probe_i_, probe_j_),
                       base[static_cast<std::size_t>(k - 1)])
          << "@k=" << k;
    }
  }

  // All three keys present: cap level-by-level via logistic, and upper levels must actually be clamped (otherwise the check is vacuous).
  const auto env = Env(1, capped);
  PrepOplus(env, *magnetic_, *work_, scratch_.get(), state_.get());
  int clamped = 0;
  for (int k = 1; k <= nlev_; ++k) {
    const double limit = capped.opdiffcap /
                         (1.0 + std::exp(capped.opdiffrate *
                                         (grid_.Zpmid(k) - *capped.opdifflev)));
    const double want = std::min(base[static_cast<std::size_t>(k - 1)], limit);
    ASSERT_NEAR(scratch_->dj(k, probe_i_, probe_j_), want,
                1.0e-6 * std::abs(want))
        << "@k=" << k;
    if (base[static_cast<std::size_t>(k - 1)] > limit) {
      ++clamped;
    }
  }
  EXPECT_GT(clamped, 1) << "这套 (cap, rate, lev) 一个层都没夹住，用例是空的";
}

// xiop2p/xiop2d (oplus.F:497-511) are the two sources for elden. Their denominators
// use distinct reaction rates and number densities, and xiop2d depends on xiop2p -- wrong ordering fails immediately.
TEST_F(OplusTest, PrepSteadyStateOfMetastableOplus) {
  const auto env = Env();
  FillAnalyticState();
  FillSources();
  FillMagnetic(kBx, kBy, kBz, kBmod2, kRlatmDeg, kDipDeg);
  PrepOplus(env, *magnetic_, *work_, scratch_.get(), state_.get());

  const double rk19 = 1.9e-7, rk20 = 2.0e-7, rk25 = 2.5e-11;
  for (int k = 1; k <= nlev_ - 1; ++k) {
    // All five cm3 densities carry xnmbar(k)'s 1+0.001*k ramp (conversion is inside
    // the level loop at oplus.F:359-363), so expectations must track it: in xiop2d's
    // denominator, the 7.7e-5 term is 5 orders of magnitude larger than the 1e-12
    // collision terms, so the 0.1% ramp shift moves the result outside tolerance.
    const double xnmbar = kXnmbar * (1.0 + 0.001 * k);
    const double o2_cm3 = xnmbar * kO2 / 32.0;
    const double o1_cm3 = xnmbar * kO1 / 16.0;
    const double n2_cm3 = xnmbar * kN2 / 28.0;
    const double n2d_cm3 = xnmbar * kN2d / 14.0;
    const double xiop2p = 0.5 * (3.0 * k + 3.0 * (k + 1)) /
                          ((4.8e-10 + 1.0e-10) * n2_cm3 + 4.0e-10 * o1_cm3 +
                           (rk19 + rk20) * kNe + 0.047 + 0.171);
    ASSERT_NEAR(state_->xiop2p(k, probe_i_, probe_j_), xiop2p, 1.0e-12 * xiop2p)
        << "@k=" << k;
    const double xiop2d = (0.5 * (5.0 * k + 5.0 * (k + 1)) +
                           rk20 * xiop2p * kNe + 0.171 * xiop2p) /
                          (8.0e-10 * n2_cm3 + 5.0e-12 * o1_cm3 + rk25 * kNe +
                           7.0e-10 * o2_cm3 + 7.7e-5);
    ASSERT_NEAR(state_->xiop2d(k, probe_i_, probe_j_), xiop2d, 1.0e-12 * xiop2d)
        << "@k=" << k;
    // Six terms of op_prod (oplus.F:514-521): qop average + three xiop2p channels +
    // three xiop2d channels.
    const double prod = 0.5 * (10.0 * k + 10.0 * (k + 1)) +
                        4.0e-10 * xiop2p * o1_cm3 + rk19 * xiop2p * kNe +
                        0.047 * xiop2p + 5.0e-12 * xiop2d * o1_cm3 +
                        rk25 * xiop2d * kNe + 7.7e-5 * xiop2d;
    ASSERT_NEAR(scratch_->op_prod(k, probe_i_, probe_j_), prod, 1.0e-12 * prod)
        << "@k=" << k;
    const double loss = 1.7e-10 * o2_cm3 + 1.8e-10 * n2_cm3 + 1.3e-10 * n2d_cm3;
    ASSERT_NEAR(scratch_->op_loss(k, probe_i_, probe_j_), loss, 1.0e-12 * loss)
        << "@k=" << k;
  }
  // Top level is extrapolated rather than solved (oplus.F:532-539); this also
  // catches using lev1 as the loop upper bound.
  for (const auto& [name, field] :
       std::vector<std::pair<const char*, const tiegcm::Field<3>*>>{
           {"xiop2p", &state_->xiop2p},
           {"xiop2d", &state_->xiop2d},
           {"op_prod", &scratch_->op_prod},
           {"op_loss", &scratch_->op_loss}}) {
    SCOPED_TRACE(name);
    const double want = 2.0 * (*field)(nlev_ - 1, probe_i_, probe_j_) -
                        (*field)(nlev_ - 2, probe_i_, probe_j_);
    ASSERT_DOUBLE_EQ((*field)(nlev_, probe_i_, probe_j_), want);
  }
}

// Folding of the two boundary conditions (oplus.F:576-593): top is Robin (folds
// row lev1 back into lev1-1 and zeros r), bottom is algebraic (folds p(lev0) into q
// and zeros p). Reassemble raw p/q/r from unmodified diff*/drift*/wind* in the same
// scratch and verify the folding identities.
TEST_F(OplusTest, PrepBoundaryConditionsFoldTopAndBottomRows) {
  const auto env = Env();
  FillAnalyticState();
  FillSources();
  FillMagnetic(kBx, kBy, kBz, kBmod2, kRlatmDeg, kDipDeg);
  PrepOplus(env, *magnetic_, *work_, scratch_.get(), state_.get());

  const double dt_coef = constants_->Dtx2inv() * env.nstep_sub;
  const auto& s = *scratch_;
  for (int j = lat0_; j <= lat1_; ++j) {
    for (int i = lon0_; i <= lon1_; ++i) {
      // Raw values before folding, assembled from unmodified fields in the same scratch.
      const auto p_raw = [&](int k) {
        return s.diffp(k, i, j) + s.driftp(k, i, j) + s.windp(k, i, j);
      };
      const auto q_raw = [&](int k) {
        return s.diffq(k, i, j) + s.driftq(k, i, j) + s.windq(k, i, j) -
               dt_coef - s.op_loss(k, i, j);
      };
      const auto r_raw = [&](int k) {
        return s.diffr(k, i, j) + s.driftr(k, i, j) + s.windr(k, i, j);
      };
      ASSERT_DOUBLE_EQ(s.p_coeff(1, i, j), 0.0) << "@(i,j)=" << i << ',' << j;
      ASSERT_DOUBLE_EQ(s.r_coeff(nlev_ - 1, i, j), 0.0);
      ASSERT_NEAR(s.q_coeff(1, i, j), q_raw(1) - p_raw(1),
                  1.0e-12 * std::abs(q_raw(1) + p_raw(1)))
          << "下边界没把 p(lev0) 折进 q(lev0) @(i,j)=" << i << ',' << j;
      const double ubcb = kBz * kBz * s.djint_tphdz0(nlev_, i, j);
      const double ubca = kBz * kBz * s.djint_tphdz1(nlev_, i, j);
      ASSERT_NEAR(s.q_coeff(nlev_ - 1, i, j),
                  q_raw(nlev_ - 1) + ubcb / ubca * r_raw(nlev_ - 1),
                  1.0e-12 * std::abs(q_raw(nlev_ - 1)))
          << "上边界的 Robin 折叠 @(i,j)=" << i << ',' << j;
      // Two RHS terms: ubcrhs = -opflux*r/A, lbcrhs = 2*p*qop/(1.5*L0-0.5*L1).
      ASSERT_NEAR(s.ubcrhs(i, j), -s.opflux(i, j) * r_raw(nlev_ - 1) / ubca,
                  1.0e-12 * std::abs(s.opflux(i, j) * r_raw(nlev_ - 1) / ubca));
      const double want_lbc =
          2.0 * p_raw(1) * work_->qop(1, i, j) /
          (1.5 * s.op_loss(1, i, j) - 0.5 * s.op_loss(2, i, j));
      ASSERT_NEAR(s.lbcrhs(i, j), want_lbc, 1.0e-12 * std::abs(want_lbc))
          << "下边界右端项 @(i,j)=" << i << ',' << j;
    }
  }
}

// smooth_oplus (oplus.F:639-708): fourth-order difference in latitude then longitude.
// The unit-step fourth difference of x^4 is 24, so for f = lat^4 + i^4 each pass
// subtracts coef*24, giving a closed-form expectation. coef = shapiro/nstep_sub --
// the only place in the sub-step loop that *divides* by nstep_sub.
TEST_F(OplusTest, SmoothSubtractsTwoFourthDifferencesScaledBySubSteps) {
  const int nstep_sub[] = {1, 10};
  for (const int sub : nstep_sub) {
    SCOPED_TRACE("nstep_sub=" + std::to_string(sub));
    const auto env = Env(sub);
    const double coef = constants_->Shapiro() / sub;
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        for (int k = 1; k <= nlev_; ++k) {
          scratch_->optm1_sub(k, i, j) = static_cast<double>(j) * j * j * j +
                                         static_cast<double>(i) * i * i * i;
        }
      }
    }
    // Latitude halo rows must not be written: pre-fill with a sentinel value.
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      if (j >= lat0_ && j <= lat1_) {
        continue;
      }
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        for (int k = 1; k <= nlev_; ++k) {
          scratch_->optm1_smooth(k, i, j) = kUntouched;
        }
      }
    }
    SmoothOplus(env, scratch_.get());
    for (int j = lat0_; j <= lat1_; ++j) {
      for (int i = lon0_; i <= lon1_; ++i) {
        const double f = static_cast<double>(j) * j * j * j +
                         static_cast<double>(i) * i * i * i;
        const double want = f - 2.0 * coef * 24.0;
        for (int k = 1; k <= nlev_; ++k) {
          ASSERT_DOUBLE_EQ(scratch_->optm1_smooth(k, i, j), want)
              << "@(k,i,j)=" << k << ',' << i << ',' << j;
        }
      }
    }
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      if (j >= lat0_ && j <= lat1_) {
        continue;
      }
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        for (int k = 1; k <= nlev_; ++k) {
          ASSERT_DOUBLE_EQ(scratch_->optm1_smooth(k, i, j), kUntouched)
              << "smooth 写到请求的纬度段之外 @(k,i,j)=" << k << ',' << i << ','
              << j;
        }
      }
    }
  }
}

// The output of iterate_oplus (oplus.F:710-963) must satisfy its own tridiagonal
// system: p*x(k-1)+q*x(k)+r*x(k+1) = explicit for k=lev0..lev1-1, with two-term
// boundary rows after folding. Locks down assembly, both boundary RHS terms, and SolveTridiagonal bounds.
TEST_F(OplusTest, IterateSolutionSatisfiesTheTridiagonalSystem) {
  const auto env = Env();
  FillAnalyticState();
  FillSources();
  FillMagnetic(kBx, kBy, kBz, kBmod2, kRlatmDeg, kDipDeg);
  FillSubStepState(/*op_slope=*/200.0, /*op_base=*/1.0e5);
  PrepOplus(env, *magnetic_, *work_, scratch_.get(), state_.get());
  SmoothOplus(env, scratch_.get());
  IterateOplus(env, *magnetic_, *state_, scratch_.get());

  const auto& s = *scratch_;
  // trsolv skips the four periodic columns at global ends (lonbeg/lonend); exclude them from the check.
  for (int j = lat0_; j <= lat1_; ++j) {
    for (int i = solve_first_; i <= solve_last_; ++i) {
      for (int k = 1; k <= nlev_ - 1; ++k) {
        double ax = s.q_coeff(k, i, j) * s.opout_sub(k, i, j);
        if (k > 1) {
          ax += s.p_coeff(k, i, j) * s.opout_sub(k - 1, i, j);
        }
        if (k < nlev_ - 1) {
          ax += s.r_coeff(k, i, j) * s.opout_sub(k + 1, i, j);
        }
        const double rhs = s.explicit_rhs(k, i, j);
        const double scale =
            std::abs(rhs) + std::abs(s.q_coeff(k, i, j) * s.opout_sub(k, i, j));
        ASSERT_NEAR(ax, rhs, 1.0e-10 * scale)
            << "三对角第 " << k << " 行不满足 @(i,j)=" << i << ',' << j;
      }
      // Top level bypasses the solver and extrapolates from lev1-1/lev1-2 (oplus.F:928).
      // Since the profile is linear in k, extrapolation must stay on that line -- sending lev1 to the solver breaks this.
      const double want_top =
          2.0 * s.opout_sub(nlev_ - 1, i, j) - s.opout_sub(nlev_ - 2, i, j);
      ASSERT_DOUBLE_EQ(s.opout_sub(nlev_, i, j), want_top)
          << "@(i,j)=" << i << ',' << j;
    }
  }
  // Four periodic columns are filled by mp_periodic_f3d (oplus.F:933): after solving,
  // they must copy the first/last two interior columns rather than keeping stale values.
  // For np>1 those pairs live on different tasks, so check directly only for np=1;
  // np=16 verifies global sums against np=1 (GlobalSumsMatchTheSerialRun below).
  if (size_ == 1) {
    for (int j = lat0_; j <= lat1_; ++j) {
      for (int k = 1; k <= nlev_; ++k) {
        ASSERT_DOUBLE_EQ(s.opout_sub(k, 1, j), s.opout_sub(k, inner_first_, j));
        ASSERT_DOUBLE_EQ(s.opout_sub(k, 2, j),
                         s.opout_sub(k, inner_second_, j));
        ASSERT_DOUBLE_EQ(s.opout_sub(k, nlonp4_ - 1, j), s.opout_sub(k, 3, j));
        ASSERT_DOUBLE_EQ(s.opout_sub(k, nlonp4_, j), s.opout_sub(k, 4, j));
      }
    }
  }
}

// post_oplus (oplus.F:965-1067): smooth lower floor, non-negative clamp, and time smoothing.
// The floor requires all four keys; time-smoothing weights are dtsmooth and dtsmooth/2*(1-dtsmooth).
TEST_F(OplusTest, PostFloorClampAndTimeSmoothing) {
  FillAnalyticState();
  FillSources();
  FillMagnetic(kBx, kBy, kBz, kBmod2, kRlatmDeg, kDipDeg);

  const auto run_post = [&](const IonosphereSpec& spec) {
    const auto env = Env(1, spec);
    // Construct a profile that drops below the floor: opout decreases with k and becomes negative at the top.
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        for (int k = 1; k <= nlev_; ++k) {
          scratch_->opout_sub(k, i, j) = 1.0e4 - 1.0e5 * k / nlev_;
          scratch_->optm1out_sub(k, i, j) = kUntouched;
        }
      }
    }
    FillSubStepState(/*op_slope=*/200.0, /*op_base=*/1.0e5);
    PostOplus(env, *magnetic_, scratch_.get());
    return env;
  };

  // One key missing -> no floor clamping, while non-negative clamping still runs
  // (so negative levels become 0). oplev is placed at Zpmid(3) with oprate=1 km^-1
  // so opmin at upper levels is ~6.5e2: the floor genuinely binds in this profile,
  // distinguishing "skipped block due to missing key" from "keys present but floor is 0".
  auto no_floor = IonosphereSpec();
  no_floor.opfloor = 2.0e3;
  no_floor.oprate = 1.0;
  no_floor.oplev = grid_.Zpmid(3);
  no_floor.oplatwidth = 20.0;
  const std::vector<IonosphereSpec> missing = {
      [&] {
        auto s = no_floor;
        s.opfloor = 0.0;
        return s;
      }(),
      [&] {
        auto s = no_floor;
        s.oprate = 0.0;
        return s;
      }(),
      [&] {
        auto s = no_floor;
        s.oplev = std::nullopt;
        return s;
      }(),
      [&] {
        auto s = no_floor;
        s.oplatwidth = 0.0;
        return s;
      }(),
  };
  for (std::size_t n = 0; n < missing.size(); ++n) {
    SCOPED_TRACE("缺一个键 " + std::to_string(n));
    run_post(missing[n]);
    // Injected profile is positive at k=1,2 (nlev_=29 -> 1e4-1e5*k/29) and negative for k>=3.
    // Positive part remains untouched: floor does not activate without all four keys.
    ASSERT_DOUBLE_EQ(scratch_->opout_sub(2, probe_i_, probe_j_),
                     1.0e4 - 2.0e5 / nlev_)
        << "地板不该在没有四个键时生效";
    // Negative part still becomes 0: non-negative clamping is independent of those four keys.
    ASSERT_DOUBLE_EQ(scratch_->opout_sub(nlev_, probe_i_, probe_j_), 0.0)
        << "非负钳制不该跟着四个键一起被跳过";
  }
  // Same profile with all four keys present -> top level must take the floor rather than 0
  // (making the second assertion above non-vacuous; fails first if floor does not bind).
  run_post(no_floor);
  ASSERT_GT(scratch_->opout_sub(nlev_, probe_i_, probe_j_), 0.0)
      << "四个键齐全时地板也没咬住：那三条「缺一个键」的断言是空的";

  // Literal expectations with all four keys present. At rlatm=25°, oplatwidth=20,
  // Gaussian factor is exp(-(25/20)^2), and the height factor at zpmid=oplev is 1/2.
  const auto spec = no_floor;
  run_post(spec);
  const double lat_factor =
      std::exp(-(kRlatmDeg * kRlatmDeg / (spec.oplatwidth * spec.oplatwidth)));
  for (int k = 1; k <= nlev_; ++k) {
    const double opmin =
        spec.opfloor * lat_factor /
        (1.0 + std::exp(-spec.oprate * (grid_.Zpmid(k) - *spec.oplev)));
    const double want =
        std::max(0.0, std::max(1.0e4 - 1.0e5 * k / nlev_, opmin));
    ASSERT_NEAR(scratch_->opout_sub(k, probe_i_, probe_j_), want,
                1.0e-9 * std::abs(want))
        << "@k=" << k;
  }

  // Time smoothing: optm1out uses *pre-step* op_sub/optm1_sub and post-clamp
  // opout (oplus.F:1053-1054).
  const double op_pre = 1.0e5 + 200.0 * 7.0;
  const double optm1_pre = 0.5 * op_pre + 3.0;
  const double want_nm =
      constants_->Dtsmooth() * op_pre +
      constants_->DtsmoothDiv2() *
          (optm1_pre + scratch_->opout_sub(7, probe_i_, probe_j_));
  ASSERT_NEAR(scratch_->optm1out_sub(7, probe_i_, probe_j_), want_nm,
              1.0e-9 * std::abs(want_nm));
  // Nothing outside interior columns may be written: halo columns must keep the sentinel.
  for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
    if (i >= lon0_ && i <= lon1_) {
      continue;
    }
    ASSERT_DOUBLE_EQ(scratch_->optm1out_sub(7, i, lat0_), kUntouched)
        << "post_oplus 写了经度晕区列 @i=" << i;
  }
}

// Fe/Fn in calc_terms (oplus.F:1148-1161) are the field-aligned drag terms for duv;
// no history variable corresponds to them, so check via two closed-form tests and a zero-at-dip-equator check.
TEST_F(OplusTest, CalcTermsFieldAlignedDragMatchesClosedForm) {
  const auto env = Env();
  FillAnalyticState();
  FillSources();
  // dipmag=0 -> sin(I)=0 -> Fa=0 -> Fe=Fn=0; cheapest directional check (using cos instead of sin makes it nonzero).
  FillMagnetic(kBx, kBy, kBz, kBmod2, kRlatmDeg, 0.0);
  FillSubStepState(200.0, 1.0e5);
  PrepOplus(env, *magnetic_, *work_, scratch_.get(), state_.get());
  SmoothOplus(env, scratch_.get());
  IterateOplus(env, *magnetic_, *state_, scratch_.get());
  CalcTerms(env, *magnetic_, scratch_.get(), state_.get());
  for (int j = lat0_; j <= lat1_; ++j) {
    for (int i = lon0_; i <= lon1_; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        ASSERT_DOUBLE_EQ(state_->fe(k, i, j), 0.0) << "@k=" << k;
        ASSERT_DOUBLE_EQ(state_->fn(k, i, j), 0.0) << "@k=" << k;
      }
    }
  }

  // 30° dip angle: compute closed-form Fa independently; Fe/Fn are Fa*cos(I) projected
  // onto sndec/csdec -- swapping the two projections exposes 0.6 vs 0.8 immediately.
  FillMagnetic(kBx, kBy, kBz, kBmod2, kRlatmDeg, kDipDeg);
  CalcTerms(env, *magnetic_, scratch_.get(), state_.get());
  const double dip = kDipDeg * M_PI / 180.0;
  for (int k = 1; k <= nlev_; ++k) {
    const double xnmbar = kXnmbar * (1.0 + 0.001 * k);
    const double fa = 353.0 * kBoltz * scratch_->diffj(k, probe_i_, probe_j_) *
                      std::sin(dip) / (367.0 * kMp * xnmbar);
    ASSERT_NEAR(state_->fe(k, probe_i_, probe_j_), fa * std::cos(dip) * kSndec,
                1.0e-12 * std::abs(fa * std::cos(dip) * kSndec))
        << "@k=" << k;
    ASSERT_NEAR(state_->fn(k, probe_i_, probe_j_), fa * std::cos(dip) * kCsdec,
                1.0e-12 * std::abs(fa * std::cos(dip) * kCsdec))
        << "@k=" << k;
  }
}

// Ten sub-steps per physical step: coefficients are computed once outside the sub-step
// loop (the rewrite at oplus.F:17-20), while dtx2inv and shapiro scale with sub-step count.
// Checks structural invariants against missing/extra copies: op's itc level must be written
// including halos, top-level extrapolation, periodic columns, and changing nstep_sub from 1 to 2 must change the result.
TEST_F(OplusTest, AdvanceWritesBothTimeLevelsIncludingHaloColumns) {
  const auto env = Env();
  FillAnalyticState();
  FillSources();
  FillMagnetic(kBx, kBy, kBz, kBmod2, kRlatmDeg, kDipDeg);
  // Seed nonzero profile on itp level of op/op_nm (read by entry copy) and sentinel on itc level:
  // the exit copy (oplus.F:159-166) writes halos too, so no sentinel may remain anywhere.
  for (int t = 0; t < 2; ++t) {
    const double fill = t == state_->itp ? 1.0 : 0.0;
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        for (int k = 1; k <= nlev_; ++k) {
          state_->op(k, i, j, t) =
              fill * (1.0e5 + 200.0 * k) + (1.0 - fill) * kUntouched;
          state_->op_nm(k, i, j, t) =
              fill * (0.5e5 + 100.0 * k) + (1.0 - fill) * kUntouched;
        }
      }
    }
  }
  const tiegcm::GlobalRingFilter no_filter = [](tiegcm::Field<3>*, int,
                                                tiegcm::RingFilterKind) {};
  AdvanceOplus(env, *magnetic_, no_filter, *work_, scratch_.get(),
               state_.get());

  // Top-level extrapolation + periodic columns, inspected directly on State's itc level.
  for (int j = lat0_; j <= lat1_; ++j) {
    for (int i = solve_first_; i <= solve_last_; ++i) {
      ASSERT_DOUBLE_EQ(state_->op(nlev_, i, j, state_->itc),
                       2.0 * state_->op(nlev_ - 1, i, j, state_->itc) -
                           state_->op(nlev_ - 2, i, j, state_->itc))
          << "@(i,j)=" << i << ',' << j;
    }
    if (size_ == 1) {
      ASSERT_DOUBLE_EQ(state_->op(10, 1, j, state_->itc),
                       state_->op(10, inner_first_, j, state_->itc));
      ASSERT_DOUBLE_EQ(state_->op(10, nlonp4_, j, state_->itc),
                       state_->op(10, 4, j, state_->itc));
    }
  }
  // Exit copy covers the full haloed domain: no column or row may remain sentinel.
  for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
    for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        ASSERT_NE(state_->op(k, i, j, state_->itc), kUntouched)
            << "@(k,i,j)=" << k << ',' << i << ',' << j;
        ASSERT_NE(state_->op_nm(k, i, j, state_->itc), kUntouched)
            << "@(k,i,j)=" << k << ',' << i << ',' << j;
      }
    }
  }
  // itc level of op_nm is time-smoothed, differing from both op and the input.
  EXPECT_NE(state_->op_nm(10, probe_i_, probe_j_, state_->itc),
            0.5e5 + 100.0 * 10);
}

// Sub-step count actually scales the step: nstep_sub=1 vs =2 must differ (both dtx2inv*nstep
// in q_coeff and shapiro/nstep change), while two runs with the same nstep_sub must be
// bit-identical (no cross-call state in scratch). Also checks fe: calc_terms runs only on
// the *last* sub-step (oplus.F:108-114); moving it to the first sub-step reads the entry
// op_sub copy, making fe identical for nstep_sub=2 and =1.
TEST_F(OplusTest, SubStepCountChangesTheSolutionAndIsRepeatable) {
  FillAnalyticState();
  FillSources();
  FillMagnetic(kBx, kBy, kBz, kBmod2, kRlatmDeg, kDipDeg);
  for (int t = 0; t < 2; ++t) {
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        for (int k = 1; k <= nlev_; ++k) {
          state_->op(k, i, j, t) = 1.0e5 + 200.0 * k;
          state_->op_nm(k, i, j, t) = 0.5e5 + 100.0 * k;
        }
      }
    }
  }
  const tiegcm::GlobalRingFilter no_filter = [](tiegcm::Field<3>*, int,
                                                tiegcm::RingFilterKind) {};
  const auto once = [&](const int sub) {
    AdvanceOplus(Env(sub), *magnetic_, no_filter, *work_, scratch_.get(),
                 state_.get());
    return std::pair(state_->op(20, probe_i_, probe_j_, state_->itc),
                     state_->fe(10, probe_i_, probe_j_));
  };
  const auto [one, one_fe] = once(1);
  const auto [twice, twice_fe] = once(2);
  EXPECT_NE(one, twice) << "子步数改到 2 之后解没变——子步的 Δt 没起作用";
  EXPECT_NE(one_fe, twice_fe) << "fe 不随子步数变——calc_terms 不在最后一个子步";
  const auto [again, again_fe] = once(1);
  EXPECT_DOUBLE_EQ(again, one)
      << "同一份子步数两次结果不同：工作区里有跨调用状态";
  EXPECT_DOUBLE_EQ(again_fe, one_fe)
      << "同一份子步数两次 fe 不同：工作区里有跨调用状态";
}

// np=1 vs np=16 parity (parallel gate for WP3-4a). The tests above check individual
// subroutines in closed form on a global np=1 domain; because oplus stencils span
// i±1/i±2 and lat±1/lat±2 and read neighbor coefficients, a decomposition bug only
// perturbs task-boundary columns -- which belong to neighbors for np>1, invisible to
// local pointwise checks. Here we sum global interior grid points and Allreduce:
// np=1 writes the reference to scratch, and np=16 reads it back (ctest fixture
// dependencies guarantee the serial case runs first).
//
// Unlike other tests, the config is intentionally non-uniform laterally: all six
// magnetic fields vary with both i and j so dvb, divbz, and Bdotdh cross-column/row
// differences are non-trivial and the weighted sum sum(i*op) is meaningful. bz stays
// positive everywhere -- production relies on magdyn dipmin clamping (magfield.F:138-141),
// so a manual setup must ensure this to avoid division by zero in djbz.
//
// Sum window is clipped to 3..nlonp4-2: periodic columns 1,2,nlonp4-1,nlonp4 are copied
// from interior columns by mp_periodic_f3d and belong to different tasks in np=1 vs np=16;
// including them would double-count or miss points (same convention as test_temperature).
TEST_F(OplusTest, GlobalSumsMatchTheSerialRun) {
  FillAnalyticState(1.0e11);
  FillSources();
  for (int j = -1; j <= grid_.Nlat() + 2; ++j) {
    for (int i = 1; i <= nlonp4_; ++i) {
      magnetic_->bx(i, j) = kBx + 0.25 * i + 0.05 * j;
      magnetic_->by(i, j) = kBy + 0.20 * i - 0.10 * j;
      magnetic_->bz(i, j) = kBz + 0.010 * i + 0.004 * j;
      magnetic_->bmod2(i, j) = kBmod2 + 0.002 * i;
      if (j >= 1 && j <= grid_.Nlat()) {
        magnetic_->rlatm(i, j) = kRlatmDeg * M_PI / 180.0 + 0.01 * j;
        magnetic_->dipmag(i, j) = kDipDeg * M_PI / 180.0 + 0.01 * i;
        magnetic_->sndec(i, j) = kSndec + 0.001 * i;
        magnetic_->csdec(i, j) = kCsdec - 0.001 * i;
      }
    }
  }
  // Prior time-level O+ also needs lateral variation: diffj reads op_sub (oplus.F:795-801),
  // which is initialized by the entry copy here (oplus.F:90-97). If uniform zero, fe/fn
  // on the first sub-step would be zero and those two reduction entries would be blind.
  for (int t = 0; t < 2; ++t) {
    for (int j = lat0_ - 2; j <= lat1_ + 2; ++j) {
      for (int i = lon0_ - 2; i <= lon1_ + 2; ++i) {
        for (int k = 1; k <= nlev_; ++k) {
          state_->op(k, i, j, t) = 1.0e5 + 200.0 * k + 50.0 * i + 30.0 * j;
          state_->op_nm(k, i, j, t) = 0.5e5 + 100.0 * k + 25.0 * i + 15.0 * j;
        }
      }
    }
  }
  // Place solar zenith angle at the midpoint of the 80..100 cosine ramp so opflux is ~1e-7
  // instead of dayside 2e8. On the coarse grid, 2e8 flux drives the top-BC RHS so hard that
  // op grows by ~10x per step (global sum reaches 1e87 after 10 sub-steps), turning the
  // reduction into an overflow race; this keeps magnitudes physical while exercising tridiagonal solve and both BC folds.
  for (int j = lat0_; j <= lat1_; ++j) {
    for (int i = lon0_; i <= lon1_; ++i) {
      work_->chi(i, j) = 90.0 * constants_->Dtr();
    }
  }
  const tiegcm::GlobalRingFilter no_filter = [](tiegcm::Field<3>*, int,
                                                tiegcm::RingFilterKind) {};
  // Ten sub-steps: production sets nstep_sub = dt/dt_ionos (default 10 in driver), and
  // calc_terms runs only on the last sub-step, so running 1 would skip the Fe/Fn path.
  AdvanceOplus(Env(10), *magnetic_, no_filter, *work_, scratch_.get(),
               state_.get());

  const int i_first = std::max(lon0_, 3);
  const int i_last = std::min(lon1_, nlonp4_ - 2);
  const int j_first = std::max(lat0_, 1);
  const int j_last = std::min(lat1_, grid_.Nlat());
  ASSERT_GT(i_last, i_first) << "本任务的内部经度被周期列吃光了";
  ASSERT_GT(j_last, j_first);

  // Self-check against lateral uniformity: at least two longitude columns in the same
  // column must have distinct solutions, otherwise the seven sums reduce to constants times grid count.
  double min_op = 0.0, max_op = 0.0;
  for (int i = i_first; i <= i_last; ++i) {
    const double v = state_->op(10, i, j_first, state_->itc);
    if (i == i_first || v < min_op) {
      min_op = v;
    }
    if (i == i_first || v > max_op) {
      max_op = v;
    }
  }
  ASSERT_GT(max_op, min_op) << "这个分解下经度方向没有差别，归约是盲的";

  // op, op_nm, xiop2p, xiop2d, fe, fn, plus longitude-weighted sum(i*op).
  constexpr int kCount = 7;
  constexpr const char* kNames[kCount] = {"op", "op_nm", "xiop2p", "xiop2d",
                                          "fe", "fn",    "i*op"};
  double local[kCount] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int j = j_first; j <= j_last; ++j) {
    for (int i = i_first; i <= i_last; ++i) {
      for (int k = 1; k <= nlev_; ++k) {
        const double op = state_->op(k, i, j, state_->itc);
        local[0] += op;
        local[1] += state_->op_nm(k, i, j, state_->itc);
        local[2] += state_->xiop2p(k, i, j);
        local[3] += state_->xiop2d(k, i, j);
        local[4] += state_->fe(k, i, j);
        local[5] += state_->fn(k, i, j);
        local[6] += i * op;
      }
    }
  }
  ASSERT_TRUE(std::isfinite(local[0]) && std::isfinite(local[4]))
      << "解里有非有限值：np=" << size_;
  // fe/fn must also be active: they are written only by calc_terms on the last sub-step;
  // skipping it leaves them all 0, whose global sum always "matches" np=1.
  ASSERT_NE(local[4], 0.0)
      << "fe 整片为 0：diffj 或 calc_terms 没接上，归约是空的";
  ASSERT_NE(local[5], 0.0)
      << "fn 整片为 0：diffj 或 calc_terms 没接上，归约是空的";

  double reduced[kCount] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  ASSERT_EQ(MPI_Allreduce(local, reduced, kCount, MPI_DOUBLE, MPI_SUM,
                          MPI_COMM_WORLD),
            MPI_SUCCESS);

  const std::filesystem::path reference =
      tiegcm::testing::ScratchDir() / "oplus_np_reduction.txt";
  if (size_ == 1) {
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
      << "；先跑 OplusTest.GlobalSumsMatchTheSerialRun（np=1 那一档）";
  std::ifstream in(reference);
  double expected[kCount] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  for (int n = 0; n < kCount; ++n) {
    in >> expected[n];
  }
  ASSERT_TRUE(static_cast<bool>(in)) << "读不了 " << reference.string();
  for (int n = 0; n < kCount; ++n) {
    const double scale =
        std::abs(expected[n]) > 1.0 ? std::abs(expected[n]) : 1.0;
    // 1e-11: the two decompositions differ only in summation order and halo exchange.
    // Observed max relative diff for np=16 vs np=1 is 5.2e-14 (xiop2p, due to cancellation
    // in sum), leaving one order of magnitude margin; any real wiring bug shifts columns >= 1e-2.
    EXPECT_NEAR(reduced[n], expected[n], 1.0e-12 * scale)
        << kNames[n] << " 的全局和与 np=1 不一致：分解或晕区/周期列交换有偏差";
  }
}

}  // namespace
