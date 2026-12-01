// WP3-3/WP3-4a 的成本计量：同一份源场、np=1，把「中性温度整步」「qinite 全部纬带」
// 「elden 全框」「oplus 一整步（十个子步）」放在同一台机器上量，回答接上化学与
// O+ 之后单步贵了多少。
//
// 它故意不是 ctest 用例：计时随机器负载漂移，写成断言就会 flaky。跑法（仓库根）
//   ./cpp/build/tests/tiegcm_bench_step runs/oneday/tiegcm_1day.json
#include <mpi.h>

#include <chrono>
#include <cstdio>
#include <memory>
#include <utility>

#include "apex.h"
#include "constants.h"
#include "domain.h"
#include "dynamo_driver.h"
#include "dynamics_step.h"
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
  // 与 test_temperature 的 fixture 同一件事：这个基准不跑 forcing 层的
  // tuvz_lbc，所以本步的新边界先用源历史里的 tlbc 顶上。少了这一步，t_lbc 是
  // 0，chapman 的 rtrp=sqrt(rp·γ/ti) 变 inf，再乘大天顶角渐近式的 0 就是
  // NaN（20 号文档 §6.10 那条潜伏三个 WP 的缺陷）。
  for (int j = domain->Lat0(); j <= domain->Lat1(); ++j) {
    for (int i = domain->Lon0(); i <= domain->Lon1(); ++i) {
      work.t_lbc(i, j) = work.tlbc(i, j);
    }
  }

  const tiegcm::DerivedConstants constants(input.grid, input.step_seconds, input.eddy_dif);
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
  // qinite 是逐纬调用的（dynamics.F:247-260 的 lat 循环就在它外面），这里把
  // 一圈纬带计成一次，与 elden 的「整个次域一次」同口径。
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
  // oplus 的编排前置件：整网格的磁场样本（driver 的 SampleOplusMagnetic，与
  // AdvanceDynamics 用的是同一份形状）与生产同款的全局环滤波回调。工作区单独一
  // 份，免得与温度步共用。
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
  // prep_oplus 在子循环之外只跑一次（oplus.F:82-88），单独量它才知道「十个子步」
  // 里系数冻结省下了多少。
  auto prep_once = [&]() {
    tiegcm::PrepOplus(oplus_env, oplus_field, work, &oplus_scratch, &state);
  };

  // 发电机链：OpenDynamo 建路由，SolveDynamo 每步做「收集→重网格→求解→写回」。
  // 状态固定，重复调用等价于同一套输入的稳态成本；第一次还会填静态二维缓存，
  // 单独量它，稳态值（其余 kReps 次）才是每步真实成本。
  tiegcm::ApexFortranBackend apex;
  if (input.magnetic.has_value() && !input.magnetic->igrf_coeffs.empty()) {
    auto igrf = apex.UseIgrfFile(input.magnetic->igrf_coeffs);
    if (!igrf) return fail(igrf.error().c_str());
  }
  tiegcm::MagneticGrid mgrid = tiegcm::MagneticGrid::FromGrid(input.grid);
  const double date = input.calendar.start_year + input.source.start.day / 366.0;
  auto geometry =
      tiegcm::SetupMagneticGeometry(date, input.grid, mgrid, apex, 1);
  if (!geometry) return fail(geometry.error().c_str());
  auto session =
      tiegcm::OpenDynamo(input.grid, *domain, *geometry, mgrid, state);
  if (!session) return fail(session.error().c_str());
  const tiegcm::SunLocation sun = apex.Sunloc(
      input.calendar.start_year, input.source.start.day, seconds);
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

  // 预热：页缓存、MKL 与 netCDF 的首次加载都不该记进任何一段。
  for (int r = 0; r < 2; ++r) {
    if (!step_once()) return fail("预热温度步失败");
    qinite_once();
    oplus_once();
    elden_once();
  }

  const Clock::time_point dcold0 = Clock::now();
  // 发电机右端要 ped/hall（lamdas 的产物）；基准不跑整步，这里先按源场算一次。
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
