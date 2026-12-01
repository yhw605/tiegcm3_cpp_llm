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
  // Interior rows + periodic columns: magnetic quantities at model longitude i
  // are stored at interior column i+2 with 2-column duplicates on each end;
  // InteriorLon maps both cases (magfield.F:122-131 and 160-178).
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
  // Outermost two latitude rings (magfield.F:145-156): take the antipodal column
  // (interior column shifted by nlon/2) and negate bx/by while keeping bz and
  // bmod2. In oplus, only divb's by(i,lat+-1) reads them; rlatm/dipmag/sndec/csdec
  // likewise omit these rows in Fortran and have no readers.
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

  // Compute ExB drift directly along contiguous columns (ColumnK), avoiding 4 transposed field inputs, 7 per-latitude heap allocations, and 4 write-backs.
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
  // calc_helium=1 runs flx_arg -> spectral Laplacian -> flx_he and no longer clamps
  // helium back to pshelb. Allowing it through without the Laplacian would silently
  // replace helium with background values. Grid mismatches on coefficients are
  // handled by interp2d in ApplyHeliumLaplacian, so they are no longer rejected here.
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
  // Sub-phase timing: enabled only when TIEGCM_PHASE_TIMING=1; rank 0 prints one
  // line per step. Adds only a bool check per block when disabled, changing no values.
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
  // ionvel uses ex/ey/ez just written by pefield and z(itp) at step entry.
  // When dynamo is false, electric field stays 0 and ui/vi/wi keep their
  // constructed 0 values, skipping the division pass.
  if (config.physics.dynamo) {
    ApplyIonDrift(*config.geometry, grid, domain, config.ntask_lon, state,
                  config.physics.gamera);
  }
  timing.Lap(&timing.ionvel);

  // dynamics.F ordering and where each item now lives (line numbers from tiegcm/src/dynamics.F):
  //   cpktkm           85  AdvanceNeutralTemperature
  //   swdot           113  Calls VerticalVelocity inside AdvanceNeutralTemperature,
  //                         writing omega at itc; read by both dt and duv
  //   ionvel          129  When dynamo is true, computes ui/vi/wi from ex/ey/ez at start of step
  //   chapman         155  AdvanceNeutralTemperature
  //   chemrates_tdep  189  Same as above
  //   qrj             216  Same as above (SolarHeating)
  //   qinite          248  Same as above, immediately after SolarHeating (accumulates, does not overwrite)
  //   aurora          264  Calls ApplyAurora after qinite when aurora=true
  //   oplus           325  AdvanceOplus (10 substeps; coefficients computed once outside subloop)
  //   elden           371  SolveElectronDensity
  //   lamdas          424  ComputeIonDrag. Conductivities and ion-drag coefficients are
  //                         now true values; the three minor ions in ne=op+o2p+nplus+n2p+nop
  //                         are now provided by elden, while lamdas reads the **itp** level
  //                         of o2p/op (dynamics.F:432-433), whose itc levels await settei
  //                         and oplus, so they are still incomplete
  //   comp_*/minor_*  472-631  WP4 (n2d, n4s, no, ar); all four wired as of 2026-10-16
  //                         (comp_n2d/n4s/no/ar + their minor_* solvers)
  //   qjnno/qjion     649/666  qjnno wired with WP4; qjion is WP3
  //   qjoule_ti       692  WP3
  //   settei          715  WP3; TE/TI are not advanced before this
  //   newton/newto3p  750/765  AdvanceNeutralTemperature
  //   (newto3p is already in neutral_step, immediately following NewtonCooling)
  //   hdif_bndlatlons 788  AdvanceNeutralTemperature
  //   hdif3           794  Same as above
  //   qjoule_tn       815  Called per latitude in this file (before dt), writing work->qji_tn
  //   dt              857  AdvanceNeutralTemperature
  //   duv             893  AdvanceWind. Lines 488-491 internally call ringfilter (duv.F:908)
  //                         on the newly solved un_upd/vn_upd to suppress polar noise,
  //                         handled by the injected uv_filter below
  //   comp_o2o        939  End of this file (2026-10-16, WP5-1)
  //   comp            960  End of this file (2026-10-17, WP5-2). The calc_helium=0 branch;
  //                         calc_helium=1 is already rejected above
  // hdif1/hdif2 belong to advance rather than dynamics in Fortran (advance.F:514/531);
  // AdvanceNeutralTemperature combines them with dynamics' hdif_bndlatlons/hdif3/dt,
  // with both halo exchanges matching Fortran one-for-one (see neutral_step.cc).
  //
  // Except for lamdas, items marked WP* above remain at initial values without being
  // written: no code in this step writes them, and rewriting a dozen 3D fields every
  // step is pure waste.

  auto prepared = PrepareNeutralTemperature(
      *config.constants, grid, domain, config.ntask_lon, config.ntask_lat,
      config.year, time.day, seconds, config.f107, config.f107a, state,
      config.work, config.eclipse, config.see, config.duff);
  if (!prepared) {
    return std::unexpected(prepared.error());
  }

  // aurora (dynamics.F:264): adds onto ionization rates already written by qrj+qinite
  // and writes qteaur. When off, work->qteaur stays 0 and settei skips it. DYNAMO and CALC_HELIUM rejections stay unchanged.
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

  // oplus (dynamics.F:325-351): 3D O+ transport, substepped nstep_sub times per
  // physics step. All inputs read itp (even omega -- swdot writes itc, whereas
  // oplus needs the previous step's value); outputs write op/op_nm at itc (with
  // halos) and 3D xiop2p/xiop2d/fe/fn. filter_op's full-circle longitude gather
  // uses the same injection mechanism as dt/duv, with order 3 and kind=kOplus
  // (the piecewise-quadratic branch of ringfilter).
  const OplusEnvironment oplus_env{*config.constants, grid,
                                   *config.domain,    config.ntask_lon,
                                   config.ntask_lat,  config.nstep_sub,
                                   config.ionosphere};
  const GlobalRingFilter op_filter =
      MakeGlobalRingFilter(*config.constants, grid, domain, config.ntask_lon);
  AdvanceOplus(oplus_env, *config.oplus_magnetic, op_filter, *config.work,
               config.oplus_scratch, state);
  timing.Lap(&timing.oplus);

  // elden (dynamics.F:371). Runs after oplus (325) and before lamdas (424); op's
  // itc level and xiop2p/xiop2d now hold true oplus values (previously they stayed
  // 0; the cost of that omission is recorded in doc 20 §6.10 item 5).
  // All inputs read itp, so placing it after the temperature step is fine;
  // writes ne/o2p at itc and 3D nplus/n2p/nop, looping only lon0:lon1 with no halos or MPI.
  SolveElectronDensity(*config.constants, grid, *config.work, lon0, lon1, lat0,
                       lat1, state);
  timing.Lap(&timing.elden);

  // lamdas (dynamics.F:418-441). Reads itp, so placing it after vs before the
  // temperature step is equivalent: nothing called here modifies itp major
  // species. Loops only lon0:lon1 and lat0:lat1 without touching halos, hence no MPI.
  ComputeIonDrag(grid, *state, itp, lon0, lon1, lat0, lat1, *config.magnetic,
                 config.ionosphere.colfac, state);
  timing.Lap(&timing.lamdas);

  // comp_n2d + minor_n2d (dynamics.F:470-502): N(2D) source/sink assembly and 3D
  // transport. Ordered after lamdas (424) and before the other three minor
  // species (472-631) and qjion (666). comp_n2d writes prod/loss/lbc/ubc per
  // latitude; minor sweeps all latitudes itself and handles periodic columns,
  // halo exchange, tridiagonal solve, and ring filtering -- ring filter's
  // full-circle longitude gather uses the same injection mechanism as dt/duv/oplus
  // (dynamics/composition layers do not touch MPI).
  // Time levels match Fortran item-for-item: comp_n2d reads itp and 3D fields
  // written by elden/oplus; minor reads SpeciesBoundaryMatrix (bndcmp, computed
  // once in init_lbc), tlbc, and omega(itc) just written by swdot -- note that
  // qjoule_tn takes itp rather than itc for those last two.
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

  // comp_n4s + minor_n4s (dynamics.F:516-551): N(4S) source/sink and transport.
  // Immediately follows minor_n2d -- comp_n4s reads the **itc** level of n2d
  // (the comment at dynamics.F:524 reads "from sub comp_n2d"), i.e. the value
  // just written by AdvanceMinor above. Moving it before n2d would neither crash
  // nor error, only feed N4S a day-old N2D.
  // Minor scratch is reused serially across species: all four calls run serially
  // within the step, and the kernel completely overwrites every scratch item it
  // reads (see the four passes in minor_species.cc).
  for (int lat = lat0; lat <= lat1; ++lat) {
    CompN4S(*config.constants, *state, itp, *config.work, lev0, lev1, lon0,
            lon1, lat, config.minor_n4s);
  }
  AdvanceMinor(minor_env, kMinorN4S, *config.minor_n4s, config.minor_scratch,
               &state->n4s, &state->n4s_nm, state);

  // comp_no + minor_no (dynamics.F:565-593): NO source/sink and transport,
  // immediately after minor_n4s. Here n4s reads itp rather than itc -- so it
  // lags n4s by one step and this ordering is not numerically rigid; only the
  // n2d ordering is rigid (dynamics.F:573 reads itc, produced by minor_n2d in
  // this step, so it must follow minor_n2d).
  for (int lat = lat0; lat <= lat1; ++lat) {
    CompNO(*config.constants, *state, itp, *config.work, lev0, lev1, lon0, lon1,
           lat, config.minor_no);
  }
  AdvanceMinor(minor_env, kMinorNO, *config.minor_no, config.minor_scratch,
               &state->no, &state->no_nm, state);

  // comp_ar + minor_ar (dynamics.F:610-629): Argon boundary conditions and
  // transport, immediately after minor_no. comp_ar takes no fields in its
  // argument list (dynamics.F:611 passes only lon0/lon1/lat); its sole input
  // values are ar_glbm, which Fortran computes once per run in alloc_ar
  // (comp_ar.F:92-143) depending only on the grid. Recomputing this same
  // nlevp1-point interpolation profile each step has negligible cost and avoids
  // adding another persistent member to config (same treatment as SpeciesBoundaryMatrix).
  // minor_ar has the exact same shape as the previous three: the species itself
  // reads itp and writes itc (dynamics.F:625-628), while only w takes itc (624).
  // It is the only one of the four species with alfa!=0, so thermal diffusion
  // actually enters minor.F:379-388 here.
  const std::vector<double> ar_glbm = ArgonGlcmProfile(grid);
  for (int lat = lat0; lat <= lat1; ++lat) {
    CompAR(ar_glbm, lon0, lon1, lat, config.minor_ar);
  }
  AdvanceMinor(minor_env, kMinorAR, *config.minor_ar, config.minor_scratch,
               &state->ar, &state->ar_nm, state);
  config.minor_scratch->EndStepCache();
  timing.Lap(&timing.minor);

  // qjnno (dynamics.F:648-658): N and NO chemical contribution to neutral
  // heating, **accumulated** into work->qtotal before qjion (666) -- both
  // accumulate, so order only affects floating-point summation order. It reads
  // n2d at itc (this step's minor_n2d output) and no/n4s at itp, not using the
  // values just written by minor_no/minor_n4s. Thus ordering wrt n2d is rigid,
  // whereas wrt no/n4s it is not.
  for (int lat = lat0; lat <= lat1; ++lat) {
    NoChemistryHeating(*config.constants, *state, itp, lev0, lev1, lon0, lon1,
                       lat, config.work);
  }

  // qjion (dynamics.F:665-684): ion chemistry contribution to neutral heating,
  // **accumulated** into work->qtotal. Reads 3D n2p/nplus/nop just written by
  // elden and xiop2p/xiop2d from oplus, while o2/o1/o2p/op/ne/xnmbar/xnmbari
  // take itp (matching Fortran item-for-item).
  for (int lat = lat0; lat <= lat1; ++lat) {
    IonChemistryHeating(*config.constants, *state, itp, lev0, lev1, lon0, lon1,
                        lat, config.work);
  }

  // qjoule_ti (dynamics.F:692-708): ion Joule heating, written to work->qji_ti
  // for settei's ion temperature. When E=0, ui/vi/wi=0, but neutral wind terms
  // and mfac*lam1 keep it non-zero.
  JouleHeatingIon(*config.constants, *state, itp, lev0, lev1, lon0, lon1, lat0,
                  lat1, config.work);
  timing.Lap(&timing.heating);

  // settei (dynamics.F:715-738): solves te/ti into itc and accumulates
  // electron-neutral and electron-ion collisional heating q_eni into
  // work->qtotal. Must precede dt, which consumes qtotal summed across
  // qrj+qinite+qjion+settei.
  const ElectronTemperatureConfig te_config{
      config.f107, config.ionosphere.electron_heating, config.ionosphere.te_cap,
      config.ionosphere.ti_cap, config.ionosphere.et};
  SolveElectronTemperature(*config.constants, *state, itp, itc,
                           *config.oplus_magnetic, te_config, lev0, lev1, lon0,
                           lon1, lat0, lat1, lon_max, config.work, state);
  timing.Lap(&timing.settei);

  // qjoule_tn (dynamics.F:812-829): neutral-temperature Joule heating, written
  // to work->qji_tn; dt separately includes it in total_heat outside qtotal
  // (dt.F:196). Fortran has no gating switch, so it still runs when E=0:
  // ui/vi/wi are 0, but (0-un)^2, (0-vn)^2, (0-(-H*omega))^2 remain, and lam1
  // has been true-valued since WP3-2.
  // Time level matters: Fortran passes w(...,itp) and scht(...,itp) -- the
  // previous step's swdot result, not the itc value just written by swdot
  // this step (which dt/duv use).
  // joulefac is now a JSON key (input.forcing.joulefac, namelist default 1.5).
  // Under GAMERA coupling, Fortran forces 1.0 (qjoule.F:129-134, MAGE mod,
  // ignoring namelist); C++ matches that without reading the JSON value.
  const double joulefac = config.physics.gamera ? 1.0 : config.joulefac;
  for (int lat = lat0; lat <= lat1; ++lat) {
    JouleHeatingNeutral(*state, itp, lev0, lev1, lon0, lon1, lat, joulefac,
                        config.work);
  }
  // dyndiag (dynamics.F:839-851): dynamo diagnostics for AMIE configuration,
  // writing work's qamie_sec/qwind_sec; secondary history QAMIE1/QWIND1 (along
  // with SIGMA1/SIGMA2) come from here. Fortran gates on iamie>0 (input.F:756-761,
  // set to 1 only when amienh/amiesh are present); on the C++ side, skipped if
  // amie was not sampled (active is false), and the writer skips it as
  // unproduced, matching def_fsech's "skip definition when data is unassociated".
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
        // InteriorLon maps model longitudes (including periodic end columns) to
        // magnetic interior columns, avoiding Fortran's bmod_lat periodic stitching (dyndiag.F:139-142).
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
      // QJH_TOT = qamie+qwind (local component from amieoutput.F:82-83, no halo
      // dependency; computed at this latitude).
      for (int i = lon0; i <= lon1; ++i) {
        for (int k = 1; k <= lev1; ++k) {
          config.work->qjh_tot_sec(k, i, lat) =
              config.work->qamie_sec(k, i, lat) +
              config.work->qwind_sec(k, i, lat);
        }
      }
    }
    // amieoutput FAC (amieoutput.F:24-80): current divergence. First exchange
    // halos of the four current fields per dyndiag_bndlatlon (reads lon+-1, lat+-1),
    // then compute fwind/famie_sec per latitude. Polar rows run afterward (reading
    // interior rows just computed in this pass), matching Fortran's lat0==1/lat1==nlat branches.
    ExchangeHalo3d(grid, domain, config.ntask_lon, config.ntask_lat,
                   {&config.work->fwindu_sec, &config.work->fwindv_sec,
                    &config.work->famieu_sec, &config.work->famiev_sec});
    // Note: do NOT add PeriodicLons3d here. Fortran's mp_bndlons_f3d uses dummy
    // PROC_NULL at the global east/west boundaries (mpi.F:1777-1779, no periodic
    // wrap), so halos stay at their allocated 0; C++ Field is already 0, matching
    // that behavior. Adding wrap-around causes a 3e-8 diff against Fortran
    // (measured 2026-10-28, file lon 0 column). Confirmed on both sides via halo
    // dump: C++ west halo is identically 0 and Fortran at the same position is 0
    // (fort_halo.txt) -- diff is not in halo, isolated to remaining top-layer inputs; see §6.169b.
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
      // Polar rows return early without reading sn; only interior rows need
      // sin at j+-1. Formula matches cons.F:304-306 verbatim (phi=(j+js-.5)*dphi,
      // js=-nlat/2) instead of sin(Glat*dtr), which differs by 1 ULP in operation order.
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

  // dt (dynamics.F:857): solves the neutral temperature tridiagonal system and
  // writes tn/tn_nm at itc. Its filter_tn uses the same full-circle longitude
  // gather as swdot's filter_w (dynamics layer does not touch MPI; injected here).
  // Placed after settei so qtotal is complete.
  const GlobalRingFilter tn_filter =
      MakeGlobalRingFilter(*config.constants, grid, domain, config.ntask_lon);
  DynamicsStep step;
  step.temperature_max_relative_residual = AdvanceTemperature(
      *config.constants, *state, itp, itc, lev0, lev1, lon0, lon1, lat0, lat1,
      lon_max, config.day, config.work, state, tn_filter);
  timing.Lap(&timing.dt);

  // glp needs a longitude halo exchange on ztmp before dldp (duv.F:647-649).
  // The dynamics layer does not touch MPI, so it is injected here. ExchangeHalo3d
  // assumes level range 1..nlevp1 and latitude +-2 halos, which this call
  // satisfies. On a single rank the full longitude circle is local, so
  // PressureGradient skips invoking this callback.
  const ZtmpHaloExchanger halo = [&](Field<3>* ztmp) {
    ExchangeHalo3d(grid, domain, config.ntask_lon, config.ntask_lat, {ztmp});
    // glp's mp_periodic_f3d: overwrite periodic columns from interior columns. This
    // must also run when ntask_lon==1 -- dt's tridiagonal solve does not write
    // periodic columns, and ztmp reads tn_upd directly.
    PeriodicLons3d(grid, domain, config.ntask_lon, 1, grid.Nlevp1(),
                   domain.Lat0(), domain.Lat1(), ztmp);
  };
  // duv ion drag: four explicit terms (duv.F:168-175) plus lxx/lyy in the
  // implicit matrix (duv.F:291-293). lxx/lyy/lxy/lyx come from lamdas above, and
  // fe/fn come from AdvanceOplus above (field-aligned drag Fa ~ diffj*sin(I)/xnmbar
  // at oplus.F:1153-1156 from O+ partial pressure gradient; non-zero even when E=0).
  // ui/vi come directly from State members: ionvel.F:97-99 computes pure ExB/B^2
  // drift with no neutral-wind term, so in the E=0 fallback configuration
  // Fortran's ui/vi are already 0, making passing 0 equivalent rather than missing.
  // filter_uv (duv.F:488-491) needs the full longitude circle, also injected from composition.
  const GlobalRingFilter uv_filter =
      MakeGlobalRingFilter(*config.constants, grid, domain, config.ntask_lon);
  const IonDrag drag{&state->ui,  &state->vi,  &state->lxx, &state->lyy,
                     &state->lxy, &state->lyx, &state->fe,  &state->fn};
  step.wind_max_relative_residual = AdvanceWind(
      *config.constants, *state, state->itp, state->itc, 1, grid.Nlevp1(),
      domain.Lon0(), domain.Lon1(), domain.Lat0(), domain.Lat1(), grid.Nlonp4(),
      config.day, &drag, config.work, state, halo, uv_filter);
  timing.Lap(&timing.duv);

  // comp_o2o (dynamics.F:938-953): assembles coefficients fs for the 3x3
  // implicit major-species chemistry chain, called per latitude as the next-to-last
  // task of the step -- comp (960) is its sole reader.
  // Actual argument time levels align: all 12 time-dependent fields take itp
  // (dynamics.F:940-948), even o2p whose itc was just written by elden; n2p/nplus/nop
  // are 3D module arrays.
  for (int lat = lat0; lat <= lat1; ++lat) {
    CompO2O(*config.constants, *state, itp, *config.work, lev0, lev1, lon0,
            lon1, lat, config.o2o_fs);
  }
  timing.Lap(&timing.comp_o2o);

  // comp (dynamics.F:960-978): coupled 3x3 block-tridiagonal solve for major
  // species O2/O/He; final stage of this step and first reader of fs. All inputs
  // read itp; writes o2/o1/he and their *_nm at itc on interior columns
  // (including periodic columns), leaving halos for the next step's advance.F:501-502.
  // From here on O2/O1 have a producer: previously those two "unadvanced full
  // fields" had errors of 2.307e-1/9.925e-1 in the ledger due to missing this (doc 20 §6.20).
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
