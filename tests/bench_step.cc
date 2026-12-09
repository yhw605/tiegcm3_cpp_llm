// WP3-3/WP3-4a cost breakdown: on the same source fields at np=1, measure
// "full neutral temperature step", "qinite across all latitude bands",
// "full-domain elden", and "full oplus step (ten substeps)" on the same machine
// to answer how much more expensive a single step is with chemistry and O+.
//
// Intentionally not a ctest case: timings drift with machine load and assertions
// would be flaky. Run from repo root:
//   ./cpp/build/tests/tiegcm_bench_step runs/oneday/tiegcm_1day.json
#include <mpi.h>

#include <chrono>
#include <cstdio>
#include <memory>
#include <utility>

#include "apex.h"
#include "constants.h"
#include "domain.h"
#include "dynamics_step.h"
#include "dynamo_driver.h"
#include "elden.h"
#include "global_filter.h"
#include "input.h"
#include "ion_drag.h"
#include "mag_geometry.h"
#include "mag_grid.h"
#include "mag_setup.h"
#include "neutral_step.h"
#include "oplus.h"
#include "qinite.h"
#include "source.h"
#include "state.h"
#include "workspace.h"

namespace {

using Clock = std::chrono::steady_clock;

double Elapsed(const Clock::time_point& from, const Clock::time_point& to) {
  return std::chrono::duration<double>(to - from).count();
}

constexpr int kReps = 10;

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  auto fail = [](const char* message) {
    std::fprintf(stderr, "%s\n", message);
    MPI_Finalize();
    return 1;
  };
  if (size != 1) return fail("这个基准只跑 np=1");
  if (argc < 2) return fail("用法: tiegcm_bench_step <config.json>");

  auto loaded = tiegcm::Input::Load(argv[1]);
  if (!loaded) return fail(loaded.error().c_str());
  const tiegcm::Input input = std::move(*loaded);
  const auto domain = tiegcm::Domain::Create(input.grid, 1, 1, 0, 0);
  if (!domain) return fail(domain.error().c_str());

  tiegcm::State state(input.grid, domain->Lon0(), domain->Lon1(),
                      domain->Lat0(), domain->Lat1());
  tiegcm::ThermalWorkspace work(input.grid, domain->Lon0(), domain->Lon1(),
                                domain->Lat0(), domain->Lat1());
  const auto read = tiegcm::ReadSource(
      input.source.file, input.source.start, input.physics, input.grid, *domain,
      &state,
      tiegcm::SourceBoundaries{&work.tlbc, &work.ulbc, &work.vlbc,
                               &work.tlbc_nm, &work.ulbc_nm, &work.vlbc_nm});
  if (!read) return fail(read.error().c_str());
  // Same as the test_temperature fixture: this benchmark does not run tuvz_lbc
  // from the forcing layer, so populate the current step's new boundary with
  // tlbc from the source history. Without this, t_lbc is 0, chapman's
  // rtrp=sqrt(rp*gamma/ti) becomes inf, and multiplying by 0 in the large-zenith
  // asymptotic branch produces NaN (the bug in doc 20 §6.10 that hid across three WPs).
  for (int j = domain->Lat0(); j <= domain->Lat1(); ++j) {
    for (int i = domain->Lon0(); i <= domain->Lon1(); ++i) {
      work.t_lbc(i, j) = work.tlbc(i, j);
    }
  }

  const tiegcm::DerivedConstants constants(input.grid, input.step_seconds,
                                           input.eddy_dif);
  const double seconds = input.source.start.hour * 3600.0 +
                         input.source.start.minute * 60.0 +
                         input.source.start.second;
  const int nlev = input.grid.Nlevp1();
  auto step_once = [&]() {
    return tiegcm::AdvanceNeutralTemperature(
        constants, input.grid, *domain, 1, 1, input.calendar.start_year,
        input.source.start.day, seconds, input.forcing.f107,
        input.forcing.f107a, &state, &work, nullptr, input.duff);
  };
  // qinite is called per latitude (the lat loop in dynamics.F:247-260 wraps it);
  // here one full latitude loop counts as one call, matching elden's "entire subdomain once".
  auto qinite_once = [&]() {
    for (int j = domain->Lat0(); j <= domain->Lat1(); ++j) {
      tiegcm::Qinite(constants, state, state.itp, 1, nlev, domain->Lon0(),
                     domain->Lon1(), j, &work);
    }
  };
  auto elden_once = [&]() {
    tiegcm::SolveElectronDensity(constants, input.grid, work, domain->Lon0(),
                                 domain->Lon1(), domain->Lat0(), domain->Lat1(),
                                 &state);
  };
  // Prerequisites for oplus orchestration: full-grid magnetic field sample
  // (SampleOplusMagnetic from driver, same shape used by AdvanceDynamics) and
  // production global ring-filter callback. Separate workspace to avoid sharing with temperature step.
  const auto& magnetic_field =
      tiegcm::testing::CachedMagField(input.grid, 2002.0 + 81.0 / 366.0);
  if (!magnetic_field) return fail(magnetic_field.error().c_str());
  const tiegcm::OplusMagnetic oplus_field =
      tiegcm::SampleOplusMagnetic(input.grid, *magnetic_field);
  tiegcm::OplusScratch oplus_scratch(input.grid, domain->Lon0(), domain->Lon1(),
                                     domain->Lat0(), domain->Lat1());
  const tiegcm::GlobalRingFilter op_filter =
      tiegcm::MakeGlobalRingFilter(constants, input.grid, *domain, 1);
  const tiegcm::OplusEnvironment oplus_env{
      constants, input.grid, *domain, 1, 1, input.nstep_sub, input.ionosphere};
  auto oplus_once = [&]() {
    tiegcm::AdvanceOplus(oplus_env, oplus_field, op_filter, work,
                         &oplus_scratch, &state);
  };
  // prep_oplus runs once outside the substep loop (oplus.F:82-88); timing it
  // separately shows how much coefficient freezing saves across "ten substeps".
  auto prep_once = [&]() {
    tiegcm::PrepOplus(oplus_env, oplus_field, work, &oplus_scratch, &state);
  };

  // Dynamo chain: OpenDynamo builds routes; SolveDynamo does "gather -> regrid -> solve -> write-back"
  // per step. With fixed state, repeated calls measure steady-state cost for the same input; the
  // first call also populates static 2D caches, so time it separately while the steady-state value
  // (remaining kReps calls) gives the true per-step cost.
  tiegcm::ApexCppBackend apex;
  if (input.magnetic.has_value() && !input.magnetic->igrf_coeffs.empty()) {
    auto igrf = apex.UseIgrfFile(input.magnetic->igrf_coeffs);
    if (!igrf) return fail(igrf.error().c_str());
  }
  tiegcm::MagneticGrid mgrid = tiegcm::MagneticGrid::FromGrid(input.grid);
  const double date =
      input.calendar.start_year + input.source.start.day / 366.0;
  auto geometry =
      tiegcm::SetupMagneticGeometry(date, input.grid, mgrid, apex, 1);
  if (!geometry) return fail(geometry.error().c_str());
  auto session =
      tiegcm::OpenDynamo(input.grid, *domain, *geometry, mgrid, state);
  if (!session) return fail(session.error().c_str());
  const tiegcm::SunLocation sun =
      apex.Sunloc(input.calendar.start_year, input.source.start.day, seconds);
  tiegcm::DynamoForcing dynamo_forcing;
  dynamo_forcing.ctpoten = input.forcing.ctpoten;
  dynamo_forcing.by_imf = 0.0;
  dynamo_forcing.heelis = input.forcing.potential_model == "HEELIS";
  dynamo_forcing.current_pg = input.physics.current_pg;
  dynamo_forcing.sun = &sun;
  auto dynamo_once = [&]() {
    return tiegcm::SolveDynamo(&*session, dynamo_forcing, &state);
  };
  auto check_dynamo = [&](const char* message) {
    auto result = dynamo_once();
    if (!result) {
      std::fprintf(stderr, "%s: %s\n", message, result.error().c_str());
      MPI_Finalize();
      std::exit(1);
    }
  };

  // Warmup: exclude page-cache, MKL, and NetCDF first-load overhead from all timed sections.
  for (int r = 0; r < 2; ++r) {
    if (!step_once()) return fail("预热温度步失败");
    qinite_once();
    oplus_once();
    elden_once();
  }

  const Clock::time_point dcold0 = Clock::now();
  // Dynamo RHS needs ped/hall (outputs of lamdas); the benchmark does not run a full step, so compute once from source fields.
  tiegcm::ComputeIonDrag(input.grid, state, state.itp, domain->Lon0(),
                         domain->Lon1(), domain->Lat0(), domain->Lat1(),
                         *magnetic_field, input.ionosphere.colfac, &state);
  check_dynamo("发电机链冷启动失败");
  const double dynamo_cold = Elapsed(dcold0, Clock::now());
  check_dynamo("发电机链预热失败");

  const Clock::time_point t0 = Clock::now();
  for (int r = 0; r < kReps; ++r) {
    if (!step_once()) return fail("温度步失败");
  }
  const Clock::time_point t1 = Clock::now();
  for (int r = 0; r < kReps; ++r) {
    qinite_once();
  }
  const Clock::time_point t2 = Clock::now();
  for (int r = 0; r < kReps; ++r) {
    elden_once();
  }
  const Clock::time_point t3 = Clock::now();
  for (int r = 0; r < kReps; ++r) {
    oplus_once();
  }
  const Clock::time_point t4 = Clock::now();
  for (int r = 0; r < kReps; ++r) {
    prep_once();
  }
  const Clock::time_point t5 = Clock::now();
  for (int r = 0; r < kReps; ++r) {
    check_dynamo("发电机链失败");
  }
  const Clock::time_point t6 = Clock::now();

  const double step = Elapsed(t0, t1) / kReps;
  const double qinite = Elapsed(t1, t2) / kReps;
  const double elden = Elapsed(t2, t3) / kReps;
  const double oplus = Elapsed(t3, t4) / kReps;
  const double prep = Elapsed(t4, t5) / kReps;
  const double dynamo = Elapsed(t5, t6) / kReps;
  if (rank == 0) {
    std::printf("np=1  %d 层 × %d 经 × %d 纬（本进程次域 %d×%d）\n", nlev,
                input.grid.Nlon(), input.grid.Nlat(),
                domain->Lon1() - domain->Lon0() + 1,
                domain->Lat1() - domain->Lat0() + 1);
    std::printf("中性温度整步（含 qrj/chapman/dt/hdif/swdot/qinite）%.6f s\n",
                step);
    std::printf("  其中 qinite 全部纬带   %.6f s  (%.1f%% of 步)\n", qinite,
                100.0 * qinite / step);
    std::printf("  elden 全框             %.6f s  (%.1f%% of 步)\n", elden,
                100.0 * elden / step);
    std::printf("  oplus 一整步（%d 子步）  %.6f s  (%.1f%% of 步)\n",
                input.nstep_sub, oplus, 100.0 * oplus / step);
    std::printf(
        "    其中 prep_oplus 一次   %.6f s  (%.1f%% of oplus，其余是子循环)\n",
        prep, 100.0 * prep / oplus);
    std::printf("两个化学内核合计         %.6f s  (%.1f%% of 步)\n",
                qinite + elden, 100.0 * (qinite + elden) / step);
    std::printf("三个电离层内核合计       %.6f s  (%.1f%% of 步)\n",
                qinite + elden + oplus,
                100.0 * (qinite + elden + oplus) / step);
    std::printf("发电机链（冷启动，含静态重网格） %.6f s\n", dynamo_cold);
    std::printf("发电机链（稳态，每步）           %.6f s\n", dynamo);
  }
  MPI_Finalize();
  return 0;
}
