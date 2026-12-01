#ifndef TIEGCM_DRIVER_TEMPERATURE_STEP_H_
#define TIEGCM_DRIVER_TEMPERATURE_STEP_H_

#include <array>
#include <cstdint>
#include <expected>
#include <string>
#include <vector>

#include "comp_o2o.h"
#include "bgrddata.h"
#include "constants.h"
#include "domain.h"
#include "gswm.h"
#include "hough.h"
#include "input.h"
#include "loop.h"
#include "lower_boundary.h"
#include "magfield.h"
#include "major_species.h"
#include "minor_species.h"
#include "model_time.h"
#include "oplus.h"
#include "workspace.h"

namespace tiegcm {

struct SunLocation;
struct HighLatOutput;
struct AuroraGeometry;
struct AmieSample;
struct MageImport;
struct SaberSeries;
struct TidiSeries;
class SpectralLaplacian;
class EclipseCatalog;
class SapsTable;
struct SeeTable;

// GSWM/Hough 下边界的分量装配（lbc.F tuvz_lbc 的顺序）：
// [mi_di, mi_sdi, nm_di, nm_sdi] 逐分量走——文件在位加 GSWM，否则 mi 分量加
// Hough（SABER/TIDI/CTMT 模式下 Hough 全跳，goto 100）。加法顺序与 Fortran
// 逐分量一致，混配（部分文件 + 部分 Hough）时也不差 ULP。
struct LowerBoundaryForcing {
  // 在位文件的文件顺序子集（LoadGswmFiles 跳过空路径，顺序不变）。
  const std::vector<GswmClimatology>* gswm = nullptr;
  // [mi_di, mi_sdi, nm_di, nm_sdi] 在位掩码。
  std::array<bool, 4> gswm_present = {false, false, false, false};
  // init 建好的 Hough 廓线（可空）。use_* 见 HoughTides。
  const HoughTides* hough = nullptr;
  // Hough 复指数的步长（= Fortran step/dt）与绝对步数（Fortran iter，
  // 从 day 0 起，time.Seconds()/step_seconds）。
  int step_seconds = 0;
  std::int64_t iter_abs = 0;
  // 背景下边界数据表（bgrd_data.F，一次读入）。非空时代替常数背景
  // （t_lbc=... 直接覆盖），之后 GSWM/Hough 照加。放末尾 + 缺省，
  // 老调用方不用改。
  const BgrdTable* bgrd = nullptr;
};

// 把已读入的 GSWM 气候态插到 time，再加成 tuvz_lbc。
// tides 为空时只有背景（181 K 与 zbound）。nlon、nlat 是模式内部格点数。
[[nodiscard]] std::expected<void, std::string> UpdateLowerBoundary(
    const LowerBoundaryForcing& forcing, int nlon, int nlat,
    const ModelTime& time, LowerBoundary* out);

// 把本步 T/U/V/Z 写入 t_lbc、u_lbc、v_lbc、z_lbc。不改 tlbc、ulbc、vlbc：
// 那三份是上一时刻的底边界，dt 结束时才把 t_lbc 存进去。
[[nodiscard]] std::expected<void, std::string> ApplyLowerBoundary(
    const LowerBoundary& boundary, int lon0, int lon1, int lat0, int lat1,
    ThermalWorkspace* work);

// 主循环挂钩。prepare 更新 *boundary，并在 work 非空时写入 t_lbc 等新边界。
// step 调用 AdvanceDynamics（dynamics.F 的编排入口，见 dynamics_step.h）。
// halo 在交换下标之后填充新的 itp。
// 指针在 RunTimeLoop 返回前必须保持有效。
// 电位和发电机不在这里调用：地理电场和 Weimer 场向电流还没有接进这一步。
struct TemperatureStepConfig {
  const DerivedConstants* constants = nullptr;
  const Grid* grid = nullptr;
  const Domain* domain = nullptr;
  int ntask_lon = 1;
  int ntask_lat = 1;
  int year = 0;
  // 0 表示 time.day 已经是物理要用的年积日（单测走这条，不折算）。
  // RunModel 填上 namelist 的 start_day 与 calendar.advance：advance>0 时
  // 主循环把越过年末的 ModelTime.day 折成下一年的年积日再交给 GSWM 与动力学。
  int calendar_start_day = 0;
  int calendar_advance = 0;
  double f107 = 0;
  double f107a = 0;
  // Joule 加热乘子（input.forcing.joulefac，namelist 缺省 1.5），直传 dynamics。
  double joulefac = 1.5;
  // Input::ionosphere 与 Input::nstep_sub，加上 oplus 的持久工作区与整网格磁场，
  // 一起转发给 DynamicsStepConfig。
  IonosphereSpec ionosphere;
  int nstep_sub = 10;
  OplusScratch* oplus_scratch = nullptr;
  const OplusMagnetic* oplus_magnetic = nullptr;
  PhysicsSpec physics;
  // 转发给 DynamicsStepConfig，只在 physics.aurora 时使用。
  const SunLocation* sun = nullptr;
  const SpectralLaplacian* helium_lap = nullptr;
  EclipseCatalog* eclipse = nullptr;
  const SapsTable* saps = nullptr;
  double kp = 1.0e36;
  double power = 0;
  double ctpoten = 0;
  double by_imf = 0;
  // 非空时每步读这两个地址。prepare 先把 IMF 时间序列或文件插到那里。
  const double* power_now = nullptr;
  const double* by_imf_now = nullptr;
  // 非空时本步用 GPI 补上的指数，而不是 JSON 里的常值。
  const double* f107_now = nullptr;
  const double* f107a_now = nullptr;
  const double* ctpoten_now = nullptr;
  const double* kp_now = nullptr;
  std::string potential_model;
  // 指向本步可变的 Weimer 结果。prepare 在动力学之前把它填好。
  const HighLatOutput* high_lat = nullptr;
  const AuroraGeometry* aurora_geometry = nullptr;
  // 指向本步 getamie 的结果。prepare 在动力学之前把它填好。
  const AmieSample* amie = nullptr;
  const MageImport* gamera = nullptr;
  const std::vector<GswmClimatology>* tides = nullptr;
  // [mi_di, mi_sdi, nm_di, nm_sdi] 在位掩码（文件顺序），Hough 交错用。
  std::array<bool, 4> gswm_present = {false, false, false, false};
  // init 建好的 Hough 廓线（可空）与步长。prepare 按 LowerBoundaryForcing
  // 交错加 GSWM/Hough。
  const HoughTides* hough = nullptr;
  int step_seconds = 0;
  // N(2D)+O2 速率开关（input.duff，缺省 false）。prepare 原样转交给 dynamics。
  bool duff = false;
  // 背景下边界数据表（bgrd_data.F，一次读入）。非空时代替常数背景，
  // 之后 GSWM/Hough 照加（只有 SABER/TIDI/CTMT 会跳过中段）。
  const BgrdTable* bgrd = nullptr;
  // 任一非空时不再加 GSWM（lbc.F 的 goto 100）。SABER 与 TIDI 可同时有；
  // CTMT 单独有。指针在 RunTimeLoop 返回前必须保持有效。
  const SaberSeries* saber = nullptr;
  const TidiSeries* tidi = nullptr;
  const GswmClimatology* ctmt = nullptr;
  // SEE 太阳通量表（soldata.F），转发给 DynamicsStepConfig。指针在
  // RunTimeLoop 返回前必须保持有效。
  const SeeTable* see = nullptr;
  LowerBoundary* boundary = nullptr;
  ThermalWorkspace* work = nullptr;
  const MagFieldDerived* magnetic = nullptr;
  const MagneticGeometry* geometry = nullptr;
  // WP4/WP5 那七份暂存。它们不是「可选的加速结构」：Fortran 把微量成分的源汇放在
  // 各自的 module 里（comp_n2d.F:19-23、comp_n4s.F:27-31、comp_no.F:15-19、
  // comp_ar.F:18-22），fs 在 chemrates_module（chemrates.F:84/154），三件 upd 场则
  // 活在 comp 的 filter_o2o 与时间平滑之间（comp.F:52-79）——全部跨过一个步内的多次
  // 逐纬度调用，因此由装配层持有。`AdvanceDynamics` 对它们为空即拒绝（20 号 §6.16/
  // §6.20/§6.21），所以这一组缺一个，主循环的 `hooks.step` 就永远停在拒绝处，
  // 「能跑满一天」这件事在循环层面根本还没开始。
  MinorSpeciesData* minor_n2d = nullptr;
  MinorSpeciesData* minor_n4s = nullptr;
  MinorSpeciesData* minor_no = nullptr;
  MinorSpeciesData* minor_ar = nullptr;
  MinorScratch* minor_scratch = nullptr;
  MajorChemistry* o2o_fs = nullptr;
  MajorSpeciesScratch* major_scratch = nullptr;
};

[[nodiscard]] LoopHooks TemperatureHooks(const TemperatureStepConfig& config);

}  // namespace tiegcm

#endif  // TIEGCM_DRIVER_TEMPERATURE_STEP_H_
