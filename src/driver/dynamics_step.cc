#include "dynamics_step.h"

#include <mpi.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "amie.h"
#include "amie_fac.h"
#include "apex.h"
#include "aurora.h"
#include "comp_ar.h"
#include "comp_n2d.h"
#include "comp_n4s.h"
#include "comp_no.h"
#include "diag_halo.h"
#include "dyndiag.h"
#include "elden.h"
#include "global_filter.h"
#include "ion_drag.h"
#include "ionvel.h"
#include "laplacian.h"
#include "local_comm.h"
#include "mag_geometry.h"
#include "mage_import.h"
#include "neutral_step.h"
#include "qinite.h"
#include "qjion.h"
#include "qjnno.h"
#include "qjoule.h"
#include "settei.h"
#include "temperature.h"
#include "wind.h"

namespace tiegcm {

OplusMagnetic SampleOplusMagnetic(const Grid& grid,
                                  const MagFieldDerived& magnetic) {
  OplusMagnetic out(grid);
  const int nlon = magnetic.nlon;
  const int nlat = magnetic.nlat;
  const int nlonp4 = grid.Nlonp4();
  // 内点行 + 周期列：模型经度 i 的磁量存在内点列 i+2 上，两端各两列是副本，
  // InteriorLon 一个映射就把这两件事都覆盖了（magfield.F:122-131 与 160-178）。
  for (int j = 1; j <= nlat; ++j) {
    for (int i = 1; i <= nlonp4; ++i) {
      const std::size_t x = magnetic.Idx(InteriorLon(i, nlon), j);
      out.bx(i, j) = magnetic.bx[x];
      out.by(i, j) = magnetic.by[x];
      out.bz(i, j) = magnetic.bz[x];
      out.bmod2(i, j) = magnetic.bmod2[x];
      out.rlatm(i, j) = magnetic.rlatm[x];
      out.rlonm(i, j) = magnetic.rlonm[x];
      out.dipmag(i, j) = magnetic.dipmag[x];
      out.sndec(i, j) = magnetic.sndec[x];
      out.csdec(i, j) = magnetic.csdec[x];
    }
  }
  // 最外两圈纬行（magfield.F:145-156）：取对跖点的那一列——内点列往后数 nlon/2
  // 个——并把 bx/by 变号，bz 与 bmod2 保持。oplus 只有 divb 的 by(i,lat±1) 会读到
  // 它们；rlatm/dipmag/sndec/csdec 在 Fortran 里同样没有这几行，也没有人读。
  const int rows[4][2] = {
      {-1, 2}, {0, 1}, {nlat + 1, nlat}, {nlat + 2, nlat - 1}};
  for (const auto& row : rows) {
    const int j = row[0], j_src = row[1];
    for (int i = 1; i <= nlonp4; ++i) {
      const int col = InteriorLon(i, nlon);
      const std::size_t x =
          magnetic.Idx(1 + (col - 1 + nlon / 2) % nlon, j_src);
      out.bx(i, j) = -magnetic.bx[x];
      out.by(i, j) = -magnetic.by[x];
      out.bz(i, j) = magnetic.bz[x];
      out.bmod2(i, j) = magnetic.bmod2[x];
    }
  }
  return out;
}

void ApplyIonDrift(const MagneticGeometry& geom, const Grid& grid,
                   const Domain& domain, int ntask_lon, State* state,
                   bool gamera_clamp = false) {
  const int nlev = grid.Nlevp1();
  if (nlev < 3) return;
  const int lon0 = domain.Lon0();
  const int lon1 = domain.Lon1();
  const int lat0 = domain.Lat0();
  const int lat1 = domain.Lat1();
  const int itp = state->itp;
  constexpr double kRe = 6.37122e8;

  static thread_local std::vector<double> eex_buf, eey_buf, eez_buf;
  eex_buf.resize(static_cast<std::size_t>(nlev));
  eey_buf.resize(static_cast<std::size_t>(nlev));
  eez_buf.resize(static_cast<std::size_t>(nlev));
  double* __restrict__ eex = eex_buf.data();
  double* __restrict__ eey = eey_buf.data();
  double* __restrict__ eez = eez_buf.data();

  // 直接按连续列（ColumnK）计算 ExB 漂移，省掉 4 场转置输入、每纬 7 次堆分配与 4 场回写。
  for (int lat = lat0; lat <= lat1; ++lat) {
    for (int i = lon0; i <= lon1; ++i) {
      const int ig = InteriorLon(i, grid.Nlon());
      const double j11 = geom.rjac[geom.RjacIdx(ig, lat, 1, 1)];
      const double j21 = geom.rjac[geom.RjacIdx(ig, lat, 2, 1)];
      const double j12 = geom.rjac[geom.RjacIdx(ig, lat, 1, 2)];
      const double j22 = geom.rjac[geom.RjacIdx(ig, lat, 2, 2)];
      const std::size_t g = geom.Geo(ig, lat);
      const double xb = geom.xb[g];
      const double yb = geom.yb[g];
      const double zb = geom.zb[g];
      const double inv_b2 = 1.0e6 / (geom.bmod[g] * geom.bmod[g]);

      const double* __restrict__ p_z =
          state->z.ColumnK(1, nlev, i, lat, itp).data();
      const double* __restrict__ p_ex =
          state->ex.ColumnK(1, nlev, i, lat).data();
      const double* __restrict__ p_ey =
          state->ey.ColumnK(1, nlev, i, lat).data();
      const double* __restrict__ p_ez =
          state->ez.ColumnK(1, nlev, i, lat).data();
      double* __restrict__ d_ui = state->ui.ColumnK(1, nlev, i, lat).data();
      double* __restrict__ d_vi = state->vi.ColumnK(1, nlev, i, lat).data();
      double* __restrict__ d_wi = state->wi.ColumnK(1, nlev, i, lat).data();
      double* __restrict__ d_et = state->etot.ColumnK(1, nlev, i, lat).data();

#pragma GCC ivdep
      for (int k = 0; k < nlev; ++k) {
        const double inv_rz = 1.0 / (kRe + p_z[k]);
        eex[k] = (j11 * p_ex[k] + j21 * p_ey[k]) * inv_rz;
        eey[k] = (j12 * p_ex[k] + j22 * p_ey[k]) * inv_rz;
      }
#pragma GCC ivdep
      for (int k = 1; k <= nlev - 2; ++k) {
        eez[k] = p_ez[k] == 0.0 ? 0.0 : p_ez[k] / (p_z[k + 1] - p_z[k - 1]);
      }
      eez[0] = 2.0 * eez[1] - eez[2];
      eez[nlev - 1] = 2.0 * eez[nlev - 2] - eez[nlev - 3];

#pragma GCC ivdep
      for (int k = 0; k < nlev; ++k) {
        double ui_m = -(eey[k] * zb + eez[k] * xb) * inv_b2;
        double vi_m = (eez[k] * yb + eex[k] * zb) * inv_b2;
        const double wi_m = (eex[k] * xb - eey[k] * yb) * inv_b2;
        if (gamera_clamp) {
          if (ui_m > 2000.0) ui_m = 2000.0;
          if (ui_m < -2000.0) ui_m = -2000.0;
          if (vi_m > 2000.0) vi_m = 2000.0;
          if (vi_m < -2000.0) vi_m = -2000.0;
        }
        d_ui[k] = ui_m * 100.0;
        d_vi[k] = vi_m * 100.0;
        d_wi[k] = wi_m * 100.0;
        d_et[k] =
            std::sqrt(eex[k] * eex[k] + eey[k] * eey[k] + eez[k] * eez[k]) *
            1.0e2;
      }
    }
  }
  PeriodicLons3dBatch(grid, domain, ntask_lon, 1, nlev, lat0, lat1,
                      {&state->ui, &state->vi, &state->wi, &state->etot});
}

std::expected<DynamicsStep, std::string> AdvanceDynamics(
    const DynamicsStepConfig& config, const ModelTime time, State* state) {
  if (config.constants == nullptr || config.grid == nullptr ||
      config.domain == nullptr || config.work == nullptr || state == nullptr) {
    return std::unexpected("动力学步缺少常量、网格、子域或工作区");
  }
  if (config.physics.dynamo && config.geometry == nullptr) {
    return std::unexpected(
        "physics.dynamo 为真，但没有磁几何，无法由 phim3d 算地理电场");
  }
  if (config.physics.aurora &&
      (config.sun == nullptr || !std::isfinite(config.sun->dipole_lon_deg))) {
    return std::unexpected(
        "physics.aurora 为真，但没有日下点 sunlons（advance.F:232 的 "
        "sunloc_apex）");
  }
  // calc_helium=1 走 flx_arg → 谱拉普拉斯 → flx_he，并且不再把氦钳回 pshelb。
  // 缺拉普拉斯时若放它过去，氦会被静默换成背景值。系数网格对不上时由
  // ApplyHeliumLaplacian 做 interp2d，这里不再拒绝。
  if (config.physics.calc_helium && config.helium_lap == nullptr) {
    return std::unexpected(
        "physics.calc_helium 为真，但没有氦的谱拉普拉斯（he_coefs）");
  }
  if (config.magnetic == nullptr) {
    return std::unexpected(
        "DynamicsStepConfig::magnetic 为空：lamdas 已经接线，缺 magdyn "
        "的派生磁场"
        "就得不到电导率与离子拖曳系数。配置层要在 run 初始化时做一次 Fortran "
        "的 "
        "tgcm.F:91 apxparm（date=start_year+start_day/366）与 tgcm.F:125 "
        "magdyn，"
        "本步只读它的结果");
  }
  if (config.oplus_scratch == nullptr || config.oplus_magnetic == nullptr) {
    return std::unexpected(
        "DynamicsStepConfig 的 oplus_scratch 或 oplus_magnetic 为空：oplus "
        "的系数"
        "要跨 nstep_sub 个子步存活（OplusScratch），它的 divb 要读整圈的 "
        "bx/by/bz"
        "（SampleOplusMagnetic 的结果）。两者都在 run 初始化时装配一次。");
  }

  if (config.minor_n2d == nullptr || config.minor_n4s == nullptr ||
      config.minor_no == nullptr || config.minor_ar == nullptr ||
      config.minor_scratch == nullptr) {
    return std::unexpected(
        "DynamicsStepConfig 的 minor_n2d/minor_n4s/minor_no/minor_ar 或 "
        "minor_scratch 为空：comp_* 写的是 Fortran 那份按任务子域分配的 "
        "<sp>_prod/<sp>_loss/<sp>_lbc/<sp>_ubc（comp_n2d.F:19-23、"
        "comp_n4s.F:27-31），跨 comp 的逐纬度调用与 minor 的求解存活；minor 的"
        "暂存各物种串用同一份（四个调用在同一步里串行，且核完全覆写自己读的每一"
        "件"
        "暂存）。两者都在 run 初始化时装配一次。");
  }
  if (config.o2o_fs == nullptr || config.major_scratch == nullptr) {
    return std::unexpected(
        "DynamicsStepConfig::o2o_fs 或 major_scratch 为空：comp_o2o 写的 fs 在 "
        "Fortran 里是 chemrates_module 的模块数组（chemrates.F:84 声明、154 "
        "分配，"
        "形状 (lon0:lon1,nlevp1,3,0:3,lat0:lat1)），跨 comp_o2o 与 comp "
        "的逐纬度"
        "循环存活，不是任何一个的局部量；major_scratch 是 comp 那三件 upd 场在"
        " filter_o2o 与时间平滑之间的跨纬度形状（comp.F:52-79 的局部数组里只有"
        "这一件要活过纬度循环）。两者都在 run 初始化时装配一次。");
  }

  const Grid& grid = *config.grid;
  const Domain& domain = *config.domain;
  const double seconds = time.hour * 3600.0 + time.minute * 60.0 + time.second;
  const int lev0 = 1;
  const int lev1 = grid.Nlevp1();
  const int lon0 = domain.Lon0();
  const int lon1 = domain.Lon1();
  const int lat0 = domain.Lat0();
  const int lat1 = domain.Lat1();
  const int lon_max = grid.Nlonp4();
  const int itp = state->itp;
  const int itc = state->itc;
  // 子阶段计时：只在 TIEGCM_PHASE_TIMING=1 时启用，0 号秩每步打一行。
  // 关着时每个块只多一次 bool 判断，不改变任何数值。
  struct StepTiming {
    bool enabled = std::getenv("TIEGCM_PHASE_TIMING") != nullptr;
    std::chrono::steady_clock::time_point mark =
        std::chrono::steady_clock::now();
    double ionvel = 0, prepare = 0, oplus = 0, elden = 0, lamdas = 0, minor = 0,
           heating = 0, settei = 0, qjoule = 0, dt = 0, duv = 0, comp_o2o = 0,
           env = 0, comp = 0;
    void Lap(double* slot) {
      if (!enabled) return;
      const auto now = std::chrono::steady_clock::now();
      *slot += std::chrono::duration<double>(now - mark).count();
      mark = now;
    }
  } timing;
  // ionvel 用的是 pefield 刚写好的 ex/ey/ez 和进入这一步时的 z(itp)。
  // dynamo 为假时电场保持 0，ui/vi/wi 也保持构造时的 0，不再走一遍除法。
  if (config.physics.dynamo) {
    ApplyIonDrift(*config.geometry, grid, domain, config.ntask_lon, state,
                  config.physics.gamera);
  }
  timing.Lap(&timing.ionvel);

  // dynamics.F 的次序，以及每一项现在的去向（行号取自 tiegcm/src/dynamics.F）：
  //   cpktkm           85  AdvanceNeutralTemperature
  //   swdot           113  AdvanceNeutralTemperature 里调 VerticalVelocity，写
  //                         omega 的 itc 层；dt 与 duv 读的都是它
  //   ionvel          129  dynamo 为真时由本步开头的 ex/ey/ez 算 ui/vi/wi
  //   chapman         155  AdvanceNeutralTemperature
  //   chemrates_tdep  189  同上
  //   qrj             216  同上（SolarHeating）
  //   qinite          248  同上，紧排在 SolarHeating 之后（累加，不是覆写）
  //   aurora          264  aurora=true 时在 qinite 之后调用 ApplyAurora
  //   oplus           325  AdvanceOplus（十个子步；系数在子循环之外算一次）
  //   elden           371  SolveElectronDensity
  //   lamdas          424  ComputeIonDrag。电导率与离子拖曳系数从这里开始是
  //                         真值；ne=op+o2p+nplus+n2p+nop 里的三种次要离子现在
  //                         由 elden 给出，但 lamdas 读的是 o2p/op 的 **itp**
  //                         层 （dynamics.F:432-433），那两层的 itc 值要等
  //                         settei 与 oplus，所以仍不齐全
  //   comp_*/minor_*  472-631  WP4（n2d、n4s、no、ar）
  //                         四条已于 2026-10-16 全部接上
  //                         （comp_n2d/n4s/no/ar + 各自的 minor_*）
  //   qjnno/qjion     649/666  qjnno 随 WP4 接上，qjion 是 WP3
  //   qjoule_ti       692  WP3
  //   settei          715  WP3；TE/TI 在此之前不推进
  //   newton/newto3p  750/765  AdvanceNeutralTemperature
  //   （newto3p 已在 neutral_step 里，紧接 NewtonCooling）
  //   hdif_bndlatlons 788  AdvanceNeutralTemperature
  //   hdif3           794  同上
  //   qjoule_tn       815  本文件里逐纬度调用（dt 之前），写 work->qji_tn
  //   dt              857  AdvanceNeutralTemperature
  //   duv             893  AdvanceWind。它内部第 488-491 行还要对刚解出的
  //                         un_upd/vn_upd 调
  //                         ringfilter（duv.F:908）压极区噪声，由下面注入的
  //                         uv_filter 完成
  //   comp_o2o        939  本文件末尾（2026-10-16，WP5-1）
  //   comp            960  本文件末尾（2026-10-17，WP5-2）。calc_helium=0 那条
  //                         分支；=1 时上面已经拒绝执行
  // hdif1/hdif2 在 Fortran 里属于 advance 而不属于
  // dynamics（advance.F:514/531），AdvanceNeutralTemperature 把它们与 dynamics
  // 的 hdif_bndlatlons/hdif3/dt 合在了一起；两次晕区交换的位置与 Fortran
  // 逐条对应（见 neutral_step.cc）。
  //
  // 除 lamdas 之外，上面标 WP* 的项都保持初值不写：这一步里没有任何代码写它们，
  // 而每步重写十几个三维场是纯粹的浪费。

  auto prepared = PrepareNeutralTemperature(
      *config.constants, grid, domain, config.ntask_lon, config.ntask_lat,
      config.year, time.day, seconds, config.f107, config.f107a, state,
      config.work, config.eclipse, config.see, config.duff);
  if (!prepared) {
    return std::unexpected(prepared.error());
  }

  // aurora（dynamics.F:264）：加在 qrj+qinite 已经写好的电离率上，并写 qteaur。
  // 关着时 work->qteaur 保持 0，settei 不加。DYNAMO 与 CALC_HELIUM 的拒绝不动。
  if (config.physics.aurora) {
    constexpr double kDtr = 3.14159265358979323846 / 180.0;
    AuroraForcing forcing;
    forcing.power = config.power;
    forcing.ctpoten = config.ctpoten;
    forcing.by_imf = config.by_imf;
    forcing.heelis = config.potential_model == "HEELIS";
    forcing.sunlon_rad = config.sun->dipole_lon_deg * kDtr;
    forcing.geometry = config.aurora_geometry;
    forcing.add_sproton = config.physics.add_sproton;
    forcing.add_helectron = config.physics.add_helectron;
    forcing.use_cion = config.physics.use_cion;
    forcing.saps = config.physics.saps;
    forcing.kp = config.kp;
    forcing.saps_table = config.saps;
    if (config.amie != nullptr && config.amie->active) {
      forcing.amie = true;
      forcing.amie_ekvg = config.amie->ekvg.data();
      forcing.amie_efxg = config.amie->efxg.data();
      forcing.amie_aurbound = config.amie->aurbound.data();
      forcing.amie_nlonp1 = grid.Nlon() + 1;
      forcing.amie_crad = config.amie->crad;
      forcing.amie_phida = config.amie->phida;
      forcing.amie_hpi_south = config.amie->hpi_south;
      forcing.amie_hpi_north = config.amie->hpi_north;
    }
    if (config.gamera != nullptr) {
      forcing.gamera = true;
      forcing.gamera_geng = config.gamera->geng.data();
      forcing.gamera_gflx = config.gamera->gflx.data();
    }
    ApplyAurora(*config.constants, grid, *state, itp, *config.oplus_magnetic,
                forcing, lev0, lev1, lon0, lon1, lat0, lat1, config.work);
  }
  timing.Lap(&timing.prepare);

  // oplus（dynamics.F:325-351）：O+ 的三维输运，每个物理步里子循环 nstep_sub 次。
  // 输入全读 itp（连 omega 也是——swdot 写的是 itc，oplus 要的是上一步那个），
  // 输出写 op/op_nm 的 itc 层（含晕区）与三维的 xiop2p/xiop2d/fe/fn。
  // filter_op 要的整圈经度收集与 dt/duv 用的是同一个注入机制，只是 order 3、
  // kind=kOplus（ringfilter 的分段二次分支）。
  const OplusEnvironment oplus_env{*config.constants, grid,
                                   *config.domain,    config.ntask_lon,
                                   config.ntask_lat,  config.nstep_sub,
                                   config.ionosphere};
  const GlobalRingFilter op_filter =
      MakeGlobalRingFilter(*config.constants, grid, domain, config.ntask_lon);
  AdvanceOplus(oplus_env, *config.oplus_magnetic, op_filter, *config.work,
               config.oplus_scratch, state);
  timing.Lap(&timing.oplus);

  // elden（dynamics.F:371）。它排在 oplus（325）之后、lamdas（424）之前；op 的
  // itc 层与 xiop2p/xiop2d 现在都是 oplus 的真值了（在此之前它们一直是 0，
  // 那个缺项的价钱记在 20 号文档 §6.10 的第 5 条）。
  // 输入全读 itp，所以放在温度步之后即可；写 ne/o2p 的 itc 层和三维的
  // nplus/n2p/nop，只循环 lon0:lon1，没有晕区、没有 MPI。
  SolveElectronDensity(*config.constants, grid, *config.work, lon0, lon1, lat0,
                       lat1, state);
  timing.Lap(&timing.elden);

  // lamdas（dynamics.F:418-441）。读 itp，所以放在温度步之后与放在之前等价：
  // 这一步里没有任何被调项改写 itp 的主成分。它只循环 lon0:lon1、lat0:lat1，
  // 不碰晕区，因此没有 MPI。
  ComputeIonDrag(grid, *state, itp, lon0, lon1, lat0, lat1, *config.magnetic,
                 config.ionosphere.colfac, state);
  timing.Lap(&timing.lamdas);

  // comp_n2d + minor_n2d（dynamics.F:470-502）：N(2D) 的源汇装配与它的 3D 输运。
  // 排在 lamdas（424）之后、微量成分其余三个物种（472-631）与 qjion（666）之前。
  // comp_n2d 逐纬度写 prod/loss/lbc/ubc，minor 自己扫全部纬度并做周期列、晕区
  // 交换、tridiagonal 求解与环滤波——环滤波要的整圈经度收集与 dt/duv/oplus 用
  // 同一套注入机制（dynamics/composition 层不碰 MPI）。
  // 时间层与 Fortran 逐条一致：comp_n2d 读 itp 与 elden/oplus 写的三维场；minor
  // 读 SpeciesBoundaryMatrix（bndcmp，init_lbc 时算一次的常量）、tlbc 与 swdot
  // 本步写好的 omega(itc)——注意这后两者在 qjoule_tn 里取的是 itp，不是 itc。
  const MinorEnvironment minor_env{
      config.constants,
      config.grid,
      config.domain,
      config.ntask_lon,
      config.ntask_lat,
      MakeGlobalRingFilter(*config.constants, grid, domain, config.ntask_lon),
      SpeciesBoundaryMatrix(config.constants->Dz()),
      &config.work->tlbc,
      config.day};
  config.minor_scratch->BeginStepCache();
  for (int lat = lat0; lat <= lat1; ++lat) {
    CompN2D(*config.constants, *state, itp, *config.work, lev0, lev1, lon0,
            lon1, lat, config.minor_n2d);
  }
  AdvanceMinor(minor_env, kMinorN2D, *config.minor_n2d, config.minor_scratch,
               &state->n2d, &state->n2d_nm, state);

  // comp_n4s + minor_n4s（dynamics.F:516-551）：N(4S) 的源汇与输运。紧排在
  // minor_n2d 之后——comp_n4s 读的是 n2d 的 **itc** 层（dynamics.F:524 那句注释
  // 写着「from sub comp_n2d」），也就是上面那次 AdvanceMinor 刚写好的值。次序换到
  // n2d 之前不会崩、也不会报错，只会让 N4S 用一整天以前的 N2D。
  // minor 的暂存各物种串用同一份：四个调用在同一步里串行，而核完全覆写它自己
  // 读的每一件暂存（见 minor_species.cc 的四遍扫描）。
  for (int lat = lat0; lat <= lat1; ++lat) {
    CompN4S(*config.constants, *state, itp, *config.work, lev0, lev1, lon0,
            lon1, lat, config.minor_n4s);
  }
  AdvanceMinor(minor_env, kMinorN4S, *config.minor_n4s, config.minor_scratch,
               &state->n4s, &state->n4s_nm, state);

  // comp_no + minor_no（dynamics.F:565-593）：NO 的源汇与输运，位置紧排在
  // minor_n4s 之后。这个文件里 n4s 取 itp 而不是 itc——所以它对 n4s 慢一步，这一
  // 段次序在数值上不是死的；死的只有 n2d 那一段（dynamics.F:573 取 itc，本步
  // minor_n2d 的产物，所以必须排在 minor_n2d 之后）。
  for (int lat = lat0; lat <= lat1; ++lat) {
    CompNO(*config.constants, *state, itp, *config.work, lev0, lev1, lon0, lon1,
           lat, config.minor_no);
  }
  AdvanceMinor(minor_env, kMinorNO, *config.minor_no, config.minor_scratch,
               &state->no, &state->no_nm, state);

  // comp_ar + minor_ar（dynamics.F:610-629）：Argon 的边界条件与输运，紧排在
  // minor_no 之后。comp_ar 的形参表里没有任何场（dynamics.F:611 只给 lon0/lon1/
  // lat），它唯一读进来的数值是 ar_glbm——Fortran 在 alloc_ar（comp_ar.F:92-143）
  // 里对整个 run 算一次，而它只依赖网格。这里每步重算一遍同一条廓线：nlevp1 点的
  // 一次插值，代价可以忽略，换来的是不必再往 config 里塞一个持久成员（与
  // SpeciesBoundaryMatrix 同一处理）。
  // minor_ar 的形状与前三条完全一致：物种本身读 itp 写 itc（dynamics.F:625-628），
  // 只有 w 取 itc（624）。它是四个物种里唯一 alfa≠0 的那个，热扩散项从这里开始
  // 真的进得了 minor.F:379-388。
  const std::vector<double> ar_glbm = ArgonGlcmProfile(grid);
  for (int lat = lat0; lat <= lat1; ++lat) {
    CompAR(ar_glbm, lon0, lon1, lat, config.minor_ar);
  }
  AdvanceMinor(minor_env, kMinorAR, *config.minor_ar, config.minor_scratch,
               &state->ar, &state->ar_nm, state);
  config.minor_scratch->EndStepCache();
  timing.Lap(&timing.minor);

  // qjnno（dynamics.F:648-658）：N 与 NO 化学对中性加热的贡献，**累加**进
  // work->qtotal，排在 qjion（666）之前——两块都是累加，先后只影响浮点求和次序。
  // 它读 n2d 的 itc（本步 minor_n2d 的产物），而 no/n4s 读 itp：minor_no/minor_n4s
  // 刚写好的那一份它用不上。所以这一段对 n2d 的次序是死的，对 no/n4s 不是。
  for (int lat = lat0; lat <= lat1; ++lat) {
    NoChemistryHeating(*config.constants, *state, itp, lev0, lev1, lon0, lon1,
                       lat, config.work);
  }

  // qjion（dynamics.F:665-684）：离子化学对中性加热的贡献，**累加**进
  // work->qtotal。读 elden 刚写的三维 n2p/nplus/nop 与 oplus 的 xiop2p/xiop2d，
  // o2/o1/o2p/op/ne/xnmbar/xnmbari 等取 itp（与 Fortran 逐条一致）。
  for (int lat = lat0; lat <= lat1; ++lat) {
    IonChemistryHeating(*config.constants, *state, itp, lev0, lev1, lon0, lon1,
                        lat, config.work);
  }

  // qjoule_ti（dynamics.F:692-708）：离子焦耳加热，写 work->qji_ti，供 settei 的
  // 离子温度用。E=0 时 ui/vi/wi=0，但中性风项与 mfac·λ₁ 让它并不为 0。
  JouleHeatingIon(*config.constants, *state, itp, lev0, lev1, lon0, lon1, lat0,
                  lat1, config.work);
  timing.Lap(&timing.heating);

  // settei（dynamics.F:715-738）：解 te/ti 写进 itc，并把电子/中性与电子/离子
  // 碰撞加热 q_eni 累加进 work->qtotal。必须排在 dt 之前——dt 消费的是
  // qrj+qinite+qjion+settei 四份累加完的 qtotal。
  const ElectronTemperatureConfig te_config{
      config.f107, config.ionosphere.electron_heating, config.ionosphere.te_cap,
      config.ionosphere.ti_cap, config.ionosphere.et};
  SolveElectronTemperature(*config.constants, *state, itp, itc,
                           *config.oplus_magnetic, te_config, lev0, lev1, lon0,
                           lon1, lat0, lat1, lon_max, config.work, state);
  timing.Lap(&timing.settei);

  // qjoule_tn（dynamics.F:812-829）：中性温度的焦耳加热，写 work->qji_tn，dt
  // 在 qtotal 之外单独把它计进 total_heat（dt.F:196）。Fortran 那里没有任何开关
  // 门控，所以 E=0 也照样要算：ui/vi/wi 是 0，但 (0-un)²、(0-vn)²、(0-(-H·omega))²
  // 三项还在，而 lam1 从 WP3-2 起是真值。
  // 时间层要紧：Fortran 传的是 w(...,itp) 与 scht(...,itp)——上一步的 swdot 结果，
  // 不是本步 swdot 刚写好的 itc（dt/duv 用的才是 itc 那一份）。
  // joulefac 现在是 JSON 键（input.forcing.joulefac，namelist 缺省 1.5）。
  // GAMERA 耦合时 Fortran 强制 1.0（qjoule.F:129-134，MAGE 修改，与 namelist
  // 无关）；C++ 同口径，不读 JSON 值。
  const double joulefac = config.physics.gamera ? 1.0 : config.joulefac;
  for (int lat = lat0; lat <= lat1; ++lat) {
    JouleHeatingNeutral(*state, itp, lev0, lev1, lon0, lon1, lat, joulefac,
                        config.work);
  }
  // dyndiag（dynamics.F:839-851）：AMIE 位形的发电机诊断，写 work 的
  // qamie_sec/qwind_sec，次历史的 QAMIE1/QWIND1（与 SIGMA1/SIGMA2 一起）从这里
  // 来。Fortran 的 iamie>0 门（input.F:756-761，amienh/amiesh 在位才置 1）；
  // C++ 侧 amie 没采样到（active 为假）就不算，写出方按无生产者跳过，
  // 与 def_fsech 的“data 未 associated 就不定义”同口径。
  if (config.amie != nullptr && config.amie->active) {
    for (int lat = lat0; lat <= lat1; ++lat) {
      DyndiagMagColumn mag;
      const int width = lon1 - lon0 + 1;
      mag.bmod.assign(static_cast<std::size_t>(width), 0.0);
      mag.dipmag.assign(static_cast<std::size_t>(width), 0.0);
      mag.sndec.assign(static_cast<std::size_t>(width), 0.0);
      mag.csdec.assign(static_cast<std::size_t>(width), 0.0);
      mag.sn2dec.assign(static_cast<std::size_t>(width), 0.0);
      for (int col = 0; col < width; ++col) {
        const int i = lon0 + col;
        // InteriorLon 把模型经度（含两端周期列）映到磁场内点列，省掉 Fortran
        // 的 bmod_lat 周期拼凑（dyndiag.F:139-142）。
        const std::size_t x =
            config.magnetic->Idx(InteriorLon(i, config.magnetic->nlon), lat);
        mag.bmod[static_cast<std::size_t>(col)] = config.magnetic->bmod2[x];
        mag.dipmag[static_cast<std::size_t>(col)] = config.magnetic->dipmag[x];
        mag.sndec[static_cast<std::size_t>(col)] = config.magnetic->sndec[x];
        mag.csdec[static_cast<std::size_t>(col)] = config.magnetic->csdec[x];
        mag.sn2dec[static_cast<std::size_t>(col)] = config.magnetic->sn2dec[x];
      }
      DyndiagSecOutputs out;
      out.qamie_sec = &config.work->qamie_sec;
      out.qwind_sec = &config.work->qwind_sec;
      out.ped_sec = &config.work->ped_sec;
      out.hall_sec = &config.work->hall_sec;
      out.qjoule_sec = &config.work->qjoule_sec;
      out.work_sec = &config.work->work_sec;
      out.wtot_sec = &config.work->wtot_sec;
      out.fwindu_sec = &config.work->fwindu_sec;
      out.fwindv_sec = &config.work->fwindv_sec;
      out.famieu_sec = &config.work->famieu_sec;
      out.famiev_sec = &config.work->famiev_sec;
      DyndiagLatitude(*state, itp, itc, mag, lev0, lev1, lon0, lon1, lat,
                      config.work->qji_tn, &out);
      // QJH_TOT = qamie+qwind（amieoutput.F:82-83 的局部分量，无晕区依赖，
      // 本纬现算）。
      for (int i = lon0; i <= lon1; ++i) {
        for (int k = 1; k <= lev1; ++k) {
          config.work->qjh_tot_sec(k, i, lat) =
              config.work->qamie_sec(k, i, lat) +
              config.work->qwind_sec(k, i, lat);
        }
      }
    }
    // amieoutput 的 FAC（amieoutput.F:24-80）：电流散度。先按 dyndiag_bndlatlon
    // 交换四个电流场的晕区（读 lon±1、lat±1），再逐纬算 fwind/famie_sec。
    // 极行后算（读本趟刚算好的内行），与 Fortran 的 lat0==1/lat1==nlat 分支同序。
    ExchangeHalo3d(grid, domain, config.ntask_lon, config.ntask_lat,
                   {&config.work->fwindu_sec, &config.work->fwindv_sec,
                    &config.work->famieu_sec, &config.work->famiev_sec});
    // 注意：不要在这里加 PeriodicLons3d。Fortran 的 mp_bndlons_f3d 在全局
    // 东西边用 dummy PROC_NULL（mpi.F:1777-1779，不做周期回绕），晕区保持
    // 分配时的 0；C++ 的 Field 本来就是 0，口径一致。加了回绕反而与 Fortran
    // 差出 3e-8（2026-10-28 实测，文件 lon 0 列）。已用 halo dump 双边确认：
    // C++ 西晕区恒 0，Fortran 同位置亦 0（fort_halo.txt）——差值不在 halo，
    // 锁定 top 层其余输入，见 §6.169b。
    config.work->fwind_sec.Fill(0.0);
    config.work->famie_sec.Fill(0.0);
    const double dlamda = config.constants->Dlamda();
    const double dphi = config.constants->Dphi();
    const int nlat = grid.Nlat();
    auto fac_lat = [&](int lat) {
      DyndiagMagColumn mag;
      const int width = lon1 - lon0 + 1;
      mag.dipmag.assign(static_cast<std::size_t>(width), 0.0);
      for (int col = 0; col < width; ++col) {
        const int i = lon0 + col;
        const std::size_t x =
            config.magnetic->Idx(InteriorLon(i, config.magnetic->nlon), lat);
        mag.dipmag[static_cast<std::size_t>(col)] = config.magnetic->dipmag[x];
      }
      AmieFacInputs fac;
      fac.fwindu_sec = &config.work->fwindu_sec;
      fac.fwindv_sec = &config.work->fwindv_sec;
      fac.famieu_sec = &config.work->famieu_sec;
      fac.famiev_sec = &config.work->famiev_sec;
      fac.dipmag_col = &mag.dipmag;
      // 极行提前返回，不读 sn；内行才需要 j±1 的正弦。公式与 cons.F:304-306
      // 逐字对应（phi=(j+js-.5)*dphi，js=-nlat/2），不用 sin(Glat*dtr)——
      // 后者结合顺序不同，差 1 ULP。
      if (lat > 1 && lat < nlat) {
        const int js = -(nlat / 2);
        fac.sn_jm1 = std::sin((lat - 1 + js - 0.5) * dphi);
        fac.sn_j = std::sin((lat + js - 0.5) * dphi);
        fac.sn_jp1 = std::sin((lat + 1 + js - 0.5) * dphi);
      }
      fac.dlamda = dlamda;
      fac.dphi = dphi;
      fac.nlat = nlat;
      fac.lat0 = lat0;
      fac.lat1 = lat1;
      AmieFacLatitude(fac, lev0, lev1, lon0, lon1, lat, &config.work->fwind_sec,
                      &config.work->famie_sec);
    };
    for (int lat = lat0; lat <= lat1; ++lat) {
      if (lat == 1 || lat == nlat) continue;
      fac_lat(lat);
    }
    if (lat0 == 1) fac_lat(1);
    if (lat1 == nlat) fac_lat(nlat);
  }
  timing.Lap(&timing.qjoule);

  // dt（dynamics.F:857）：解中性温度的三对角系统，写 tn/tn_nm 的 itc 层。它的
  // filter_tn 与 swdot 的 filter_w 用同一套整圈经度收集（dynamics 层不碰 MPI，
  // 从这里注入）。放在 settei 之后，qtotal 才齐。
  const GlobalRingFilter tn_filter =
      MakeGlobalRingFilter(*config.constants, grid, domain, config.ntask_lon);
  DynamicsStep step;
  step.temperature_max_relative_residual = AdvanceTemperature(
      *config.constants, *state, itp, itc, lev0, lev1, lon0, lon1, lat0, lat1,
      lon_max, config.day, config.work, state, tn_filter);
  timing.Lap(&timing.dt);

  // glp 在 dldp 之前要交换 ztmp 的经度晕区（duv.F:647-649）。dynamics 层不碰
  // MPI，所以在这里注入。ExchangeHalo3d 假定层的范围是 1..nlevp1、纬度带 ±2
  // 晕区，下面这次调用正好满足。单进程时整圈经度都在本任务里，PressureGradient
  // 自己就不会调这个回调。
  const ZtmpHaloExchanger halo = [&](Field<3>* ztmp) {
    ExchangeHalo3d(grid, domain, config.ntask_lon, config.ntask_lat, {ztmp});
    // glp 的 mp_periodic_f3d：把周期列用内部列覆盖。这一步在 ntask_lon==1 时
    // 也必须执行——dt 的三对角解不写周期列，ztmp 又直接读 tn_upd。
    PeriodicLons3d(grid, domain, config.ntask_lon, 1, grid.Nlevp1(),
                   domain.Lat0(), domain.Lat1(), ztmp);
  };
  // duv 的离子拖曳：显式四项（duv.F:168-175）加进隐式矩阵的 lxx/lyy
  // （duv.F:291-293）。lxx/lyy/lxy/lyx 由上面的 lamdas 给出，fe/fn 由上面的
  // AdvanceOplus 给出（oplus.F:1153-1156 的场向拖曳 Fa∝diffj·sin(I)/xnmbar，来自
  // O+ 的部分压梯度，E=0 时并不为 0）。ui/vi 直接取 State 的成员：
  // ionvel.F:97-99 算的是纯 E×B/B² 漂移，式子里没有中性风项，所以 E=0 的降级
  // 位形里 Fortran 的 ui/vi 本来就是 0，传 0 是等价的而不是缺项。
  // filter_uv（duv.F:488-491）要整圈经度，同样从 composition 注入。
  const GlobalRingFilter uv_filter =
      MakeGlobalRingFilter(*config.constants, grid, domain, config.ntask_lon);
  const IonDrag drag{&state->ui,  &state->vi,  &state->lxx, &state->lyy,
                     &state->lxy, &state->lyx, &state->fe,  &state->fn};
  step.wind_max_relative_residual = AdvanceWind(
      *config.constants, *state, state->itp, state->itc, 1, grid.Nlevp1(),
      domain.Lon0(), domain.Lon1(), domain.Lat0(), domain.Lat1(), grid.Nlonp4(),
      config.day, &drag, config.work, state, halo, uv_filter);
  timing.Lap(&timing.duv);

  // comp_o2o（dynamics.F:938-953）：装配主成分那条 3×3 隐式化学链的系数 fs，
  // 逐纬度调用，排在本步的最后一件事上——comp（960）是它唯一的读者。
  // 实参表的时间层是齐的：十二个带时间维的量全取 itp（dynamics.F:940-948），
  // 连 elden 本步刚写过 itc 的 o2p 也是 itp；n2p/nplus/nop 是三维的模块量。
  for (int lat = lat0; lat <= lat1; ++lat) {
    CompO2O(*config.constants, *state, itp, *config.work, lev0, lev1, lon0,
            lon1, lat, config.o2o_fs);
  }
  timing.Lap(&timing.comp_o2o);

  // comp（dynamics.F:960-978）：主成分 O2/O/He 的 3×3 块三对角联立解，是本步的
  // 最后一段，也是 fs 的第一个读者。输入全取 itp，输出写 o2/o1/he 与它们的 *_nm
  // 在 itc 的内部列（含周期列），晕区留给下一步的 advance.F:501-502。
  // 从这里开始 O2/O1 有了生产者：接上之前台账上那两场「整场一步没推进」的
  // 2.307e-1/9.925e-1 就是缺它的价钱（20 号文档 §6.20）。
  MajorSpeciesEnvironment major_env{
      config.constants,
      config.grid,
      config.domain,
      config.ntask_lon,
      config.ntask_lat,
      MakeGlobalRingFilter(*config.constants, grid, domain, config.ntask_lon),
      SpeciesBoundaryMatrix(config.constants->Dz()),
      &config.work->tlbc,
      false,
      {},
      config.day};
  major_env.calc_helium = config.physics.calc_helium;
  major_env.enforce_n2 = config.physics.enforce_n2;
  timing.Lap(&timing.env);
  if (config.physics.calc_helium) {
    major_env.helium_laplacian = [&](const Surface& flx_arg, Surface* flx_out) {
      ApplyHeliumLaplacian(*config.helium_lap, grid, domain, config.ntask_lon,
                           config.ntask_lat, flx_arg, flx_out);
    };
  }
  AdvanceMajorSpecies(major_env, *config.o2o_fs, config.major_scratch,
                      *config.work, state);
  timing.Lap(&timing.comp);
  if (timing.enabled) {
    int initialized = 0;
    int rank = 0;
    MPI_Initialized(&initialized);
    if (initialized) {
      MPI_Comm_rank(ModelComm(), &rank);
    }
    if (rank == 0) {
      std::fprintf(
          stderr,
          "[dyn] ionvel %.2f prep %.2f oplus %.2f elden %.2f lamdas %.2f "
          "minor %.2f heat %.2f settei %.2f qjtn %.2f dt %.2f duv %.2f "
          "comp_o2o %.2f env %.2f comp %.2f\n",
          timing.ionvel, timing.prepare, timing.oplus, timing.elden,
          timing.lamdas, timing.minor, timing.heating, timing.settei,
          timing.qjoule, timing.dt, timing.duv, timing.comp_o2o, timing.env,
          timing.comp);
    }
  }
  return step;
}

}  // namespace tiegcm
