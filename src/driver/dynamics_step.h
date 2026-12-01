#ifndef TIEGCM_DRIVER_DYNAMICS_STEP_H_
#define TIEGCM_DRIVER_DYNAMICS_STEP_H_

#include <expected>
#include <string>

#include "aurora.h"
#include "comp_o2o.h"
#include "constants.h"
#include "domain.h"
#include "input.h"
#include "magfield.h"
#include "major_species.h"
#include "minor_species.h"
#include "model_time.h"
#include "oplus.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

struct SunLocation;
struct MagneticGeometry;
class SpectralLaplacian;
class EclipseCatalog;
class SapsTable;
struct AmieSample;
struct MageImport;
struct SeeTable;

// 把 magdyn 的内点派生场搬到 oplus 要用的整网格形状上（周期列与最外两圈纬行）。
// 对应 Fortran 的 magfield_module：bx/by/bz/bmod2 在 (nlonp4,-1:nlat+2) 上，内点
// 列 i 落在模型经度 i+2（magfield.F:122-131），周期列按 magfield.F:160-178 复制，
// 纬行 j=-1,0,nlat+1,nlat+2 按 magfield.F:145-156 取对跖点、bx/by 变号。
// 一个 run 只做一次（apxparm+magdyn 也是只做一次），所以别放进每步的工作区。
[[nodiscard]] OplusMagnetic SampleOplusMagnetic(
    const Grid& grid, const MagFieldDerived& magnetic);

// dynamics.F 一个物理步的编排入口。
struct DynamicsStepConfig {
  const DerivedConstants* constants = nullptr;
  const Grid* grid = nullptr;
  const Domain* domain = nullptr;
  int ntask_lon = 1;
  int ntask_lat = 1;
  int year = 0;
  // 年积日 1..366（Fortran iday）：eddy_dif>0 时涡扩散背景按日查表。
  // 由 temperature_step 的 prepare 按 physics.day 折好传进来。故意不给缺省，
  // 漏设的构造点编译即报错（day=0 会被钳到 1 月 1 日，静默用错天）。
  int day;
  // N(2D)+O2 速率开关（input.duff，缺省 false 即 Fortran 缺省 .false.）。
  bool duff = false;
  double f107 = 0;
  double f107a = 0;
  // Joule 加热乘子（input.forcing.joulefac，namelist 缺省 1.5）。
  double joulefac = 1.5;
  PhysicsSpec physics;
  // 极光椭圆的外强迫。power/ctpoten 来自 JSON 的 forcing；by_imf 在 HEELIS 且
  // namelist 没写 BY 时是 0（input.F:2145-2148）。potential_model 为 "HEELIS"
  // 时对 by 限幅。sun 是本步 sunloc 的结果，aurora 用它的偶极经度当 sunlons。
  // aurora 为假时这四项不读。
  const SunLocation* sun = nullptr;
  // calc_helium=1 时用它做 flx_arg 的水平拉普拉斯。为空则拒绝。
  // 系数网格对不上模式网格时，拉普拉斯内部做 interp2d。
  const SpectralLaplacian* helium_lap = nullptr;
  // doEclipse。空指针不乘太阳加热。目录本身跨步保留圆周量，调用方持有。
  EclipseCatalog* eclipse = nullptr;
  const SapsTable* saps = nullptr;
  double kp = 1.0e36;
  double power = 0;
  double ctpoten = 0;
  double by_imf = 0;
  std::string potential_model;
  // Weimer 本步的椭圆。为空则极光仍只用 aurora_cons。
  const AuroraGeometry* aurora_geometry = nullptr;
  // 本步 getamie。active 为假时极光不改 alfa/flux。
  const AmieSample* amie = nullptr;
  // import_mage 的结果。空着时极光不读 geng/gflx。
  const MageImport* gamera = nullptr;
  ThermalWorkspace* work = nullptr;
  // magdyn 的派生磁场（tgcm.F:91 的 apxparm + tgcm.F:125 的 magdyn，整个 run
  // 只做一次，历元固定为 start_year+start_day/366）。lamdas 已经接线，所以缺
  // 它就不能算，配置层必须显式装配好传进来。
  const MagFieldDerived* magnetic = nullptr;
  // ionvel 要的 rjac 与原始高斯分量。dynamo 为真时必须有；为假时不读。
  const MagneticGeometry* geometry = nullptr;
  // oplus 的四件：namelist 的那七个 O+ 键与 COLFAC、子步数、它自己的持久工作区、
  // 以及按整网格取好的磁场。NSTEP_SUB 取自 Input::nstep_sub（input.F:616 默认
  // 10）；COLFAC 由 lamdas 与 oplus 共用同一个 IonosphereSpec::colfac，所以这里
  // 不再有第二个副本。缺工作区或磁场就拒绝执行，理由同 magnetic。
  IonosphereSpec ionosphere;
  int nstep_sub = 10;
  OplusScratch* oplus_scratch = nullptr;
  const OplusMagnetic* oplus_magnetic = nullptr;
  // SEE 太阳通量表（soldata.F）。非空时本步光谱由它插值给出，不再走 EUVAC；
  // 空指针保持旧行为。表由调用方持有，整个 run 有效。
  const SeeTable* see = nullptr;
  // WP4 的微量成分。Fortran 把每个物种的源汇/边界放在自己的 module 里
  //（comp_n2d.F:19-23、comp_n4s.F:27-31、comp_no.F:15-19、comp_ar.F:18-22），minor
  // 的局部数组则各物种串用同一份（核完全覆写它自己读的每一件暂存），所以这里是每
  // 物种一个 MinorSpeciesData、全局一份 MinorScratch。接线到哪个物种就要求哪个不
  // 为空，缺了就拒绝执行（理由同 magnetic/oplus_magnetic）。
  MinorSpeciesData* minor_n2d = nullptr;
  MinorSpeciesData* minor_n4s = nullptr;
  MinorSpeciesData* minor_no = nullptr;
  MinorSpeciesData* minor_ar = nullptr;
  MinorScratch* minor_scratch = nullptr;
  // WP5 的主成分化学系数 fs。Fortran 把它放在 chemrates_module 里，由 chemrates
  // 分配（chemrates.F:154）、comp_o2o 填、comp 读——跨那两个调用的逐纬度循环存活，
  // 所以它也是编排层持有的一份暂存，而不是 comp_o2o 的局部量。
  MajorChemistry* o2o_fs = nullptr;
  // comp 的求解暂存（三件 upd 场的跨纬度形状 + 装配好的块系数）。与 MinorScratch
  // 同一处理：Fortran 那边是 comp 的局部数组，但 filter_o2o 与时间平滑之间要用它。
  MajorSpeciesScratch* major_scratch = nullptr;
};

struct DynamicsStep {
  double temperature_max_relative_residual = 0;
  double wind_max_relative_residual = 0;
};

// 按 dynamics.F 的次序推进一个物理步；未移植的项在 .cc 里逐条标注去向。
// physics.dynamo 为真时拒绝执行。physics.calc_helium 为真时要有与模式网格
// 相同的谱拉普拉斯，否则拒绝。physics.aurora 为真时要有本步的日下点。
[[nodiscard]] std::expected<DynamicsStep, std::string> AdvanceDynamics(
    const DynamicsStepConfig& config, ModelTime time, State* state);

}  // namespace tiegcm

#endif  // TIEGCM_DRIVER_DYNAMICS_STEP_H_
