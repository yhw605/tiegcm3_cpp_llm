// Arbitrary-process-count benchmark for the dynamo chain: runs OpenDynamo once + SolveDynamo
// repeatedly with fixed state, measuring steady-state "gather -> regrid -> solve -> write back".
// Before entering SolveDynamo, completes elden and lamdas (which in production run earlier in the
// same step); otherwise conductivities are incomplete and the matrix is singular.
// Intentionally not registered as a ctest: timings drift with machine load.
//   mpirun -np 16 ./cpp/build-o2/tests/tiegcm_bench_dynamo \
//     runs/oneday/tiegcm_1day_dynamo24h.json
#include <mpi.h>

#include <chrono>
#include <cstdio>
#include <ctime>
#include <memory>
#include <utility>

#include "apex.h"
#include "constants.h"
#include "domain.h"
#include "dynamo_driver.h"
#include "elden.h"
#include "halo.h"
#include "input.h"
#include "ion_drag.h"
#include "mag_geometry.h"
#include "mag_grid.h"
#include "mag_setup.h"
#include "neutral_step.h"
#include "source.h"
#include "state.h"
#include "workspace.h"

namespace {

using Clock = std::chrono::steady_clock;
constexpr int kReps = 5;

}  // namespace

int main(int argc, char** argv) {
  MPI_Init(&argc, &argv);
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  if (argc < 2) {
    if (rank == 0)
      std::fprintf(stderr, "用法: tiegcm_bench_dynamo <config.json>\n");
    MPI_Finalize();
    return 2;
  }
  auto loaded = tiegcm::Input::Load(argv[1]);
  if (!loaded) {
    if (rank == 0) std::fprintf(stderr, "%s\n", loaded.error().c_str());
    MPI_Finalize();
    return 1;
  }
  const tiegcm::Input input = std::move(*loaded);
  const int ntask_lon = input.mpi ? input.mpi->ntask_lon : 1;
  const int ntask_lat = input.mpi ? input.mpi->ntask_lat : 1;
  if (ntask_lon * ntask_lat != size) {
    if (rank == 0) std::fprintf(stderr, "mpi 分解与进程数不符\n");
    MPI_Finalize();
    return 1;
  }
  auto domain = tiegcm::Domain::Create(input.grid, ntask_lon, ntask_lat,
                                       rank % ntask_lon, rank / ntask_lon);
  if (!domain) {
    if (rank == 0) std::fprintf(stderr, "%s\n", domain.error().c_str());
    MPI_Finalize();
    return 1;
  }
  tiegcm::State state(input.grid, domain->Lon0(), domain->Lon1(),
                      domain->Lat0(), domain->Lat1());
  tiegcm::ThermalWorkspace work(input.grid, domain->Lon0(), domain->Lon1(),
                                domain->Lat0(), domain->Lat1());
  const auto read = tiegcm::ReadSource(
      input.source.file, input.source.start, input.physics, input.grid, *domain,
      &state,
      tiegcm::SourceBoundaries{&work.tlbc, &work.ulbc, &work.vlbc,
                               &work.tlbc_nm, &work.ulbc_nm, &work.vlbc_nm});
  if (!read) {
    if (rank == 0) std::fprintf(stderr, "%s\n", read.error().c_str());
    MPI_Finalize();
    return 1;
  }
  if (auto halo =
          tiegcm::FillHalos(input.grid, *domain, ntask_lon, ntask_lat, &state);
      !halo) {
    if (rank == 0) std::fprintf(stderr, "%s\n", halo.error().c_str());
    MPI_Finalize();
    return 1;
  }
  const tiegcm::DerivedConstants constants(input.grid, input.step_seconds,
                                           input.eddy_dif);
  const double seconds = input.source.start.hour * 3600.0 +
                         input.source.start.minute * 60.0 +
                         input.source.start.second;
  // In production, elden/lamdas follow the temperature step: qtef/qrj/qinite must be populated,
  // otherwise electron density and conductivities are unformed and the dynamo matrix is singular.
  // Run one neutral temperature step first to populate the workspace.
  auto advanced = tiegcm::AdvanceNeutralTemperature(
      constants, input.grid, *domain, ntask_lon, ntask_lat,
      input.calendar.start_year, input.source.start.day, seconds,
      input.forcing.f107, input.forcing.f107a, &state, &work, nullptr,
      input.duff);
  if (!advanced) {
    if (rank == 0)
      std::fprintf(stderr, "温度步失败: %s\n", advanced.error().c_str());
    MPI_Finalize();
    return 1;
  }
  tiegcm::SolveElectronDensity(constants, input.grid, work, domain->Lon0(),
                               domain->Lon1(), domain->Lat0(), domain->Lat1(),
                               &state);
  const double date =
      input.calendar.start_year + input.source.start.day / 366.0;
  const auto& magnetic = tiegcm::testing::CachedMagField(input.grid, date);
  if (!magnetic) {
    if (rank == 0) std::fprintf(stderr, "%s\n", magnetic.error().c_str());
    MPI_Finalize();
    return 1;
  }
  tiegcm::ComputeIonDrag(input.grid, state, state.itp, domain->Lon0(),
                         domain->Lon1(), domain->Lat0(), domain->Lat1(),
                         *magnetic, input.ionosphere.colfac, &state);

  tiegcm::ApexCppBackend apex;
  if (input.magnetic.has_value() && !input.magnetic->igrf_coeffs.empty()) {
    auto igrf = apex.UseIgrfFile(input.magnetic->igrf_coeffs);
    if (!igrf) {
      if (rank == 0) std::fprintf(stderr, "%s\n", igrf.error().c_str());
      MPI_Finalize();
      return 1;
    }
  }
  tiegcm::MagneticGrid mgrid = tiegcm::MagneticGrid::FromGrid(input.grid);
  auto geometry =
      tiegcm::SetupMagneticGeometry(date, input.grid, mgrid, apex, 1);
  if (!geometry) {
    if (rank == 0) std::fprintf(stderr, "%s\n", geometry.error().c_str());
    MPI_Finalize();
    return 1;
  }
  auto session =
      tiegcm::OpenDynamo(input.grid, *domain, *geometry, mgrid, state);
  if (!session) {
    if (rank == 0) std::fprintf(stderr, "%s\n", session.error().c_str());
    MPI_Finalize();
    return 1;
  }
  const tiegcm::SunLocation sun =
      apex.Sunloc(input.calendar.start_year, input.source.start.day, seconds);
  tiegcm::DynamoForcing forcing;
  forcing.ctpoten = input.forcing.ctpoten;
  forcing.by_imf = 0.0;
  forcing.heelis = input.forcing.potential_model == "HEELIS";
  forcing.current_pg = input.physics.current_pg;
  forcing.sun = &sun;
  auto once = [&]() { return tiegcm::SolveDynamo(&*session, forcing, &state); };
  auto fail = [&](const char* what, const std::string& why) {
    if (rank == 0) std::fprintf(stderr, "%s: %s\n", what, why.c_str());
    MPI_Finalize();
    return 1;
  };
  for (int warm = 0; warm < 2; ++warm) {
    auto result = once();
    if (!result) return fail("发电机链预热失败", result.error());
  }
  MPI_Barrier(MPI_COMM_WORLD);
  const Clock::time_point t0 = Clock::now();
  const std::clock_t c0 = std::clock();
  for (int r = 0; r < kReps; ++r) {
    auto result = once();
    if (!result) return fail("发电机链失败", result.error());
  }
  const double wall =
      std::chrono::duration<double>(Clock::now() - t0).count() / kReps;
  const double cpu =
      static_cast<double>(std::clock() - c0) / CLOCKS_PER_SEC / kReps;
  double wall_max = 0.0;
  double cpu_max = 0.0;
  MPI_Reduce(&wall, &wall_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Reduce(&cpu, &cpu_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  if (rank == 0) {
    std::printf(
        "np=%d 发电机链稳态 %.4f s/步（墙钟最慢 rank）  %.4f s/步（CPU 最慢 "
        "rank）\n",
        size, wall_max, cpu_max);
  }
  MPI_Finalize();
  return 0;
}
