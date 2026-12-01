#include "temperature_step.h"

#include "calendar.h"
#include "climatology.h"
#include "dynamics_step.h"
#include "halo.h"
#include "high_lat_potential.h"

namespace tiegcm {

std::expected<void, std::string> UpdateLowerBoundary(
    const LowerBoundaryForcing& forcing, const int nlon, const int nlat,
    const ModelTime& time, LowerBoundary* out) {
  if (out == nullptr) {
    return std::unexpected("UpdateLowerBoundary: 输出为空");
  }
  if (nlon < 1 || nlat < 1) {
    return std::unexpected("UpdateLowerBoundary: 网格过小");
  }
  // Treat nullptr gswm as empty (caller normalizes both replace_gswm and nullptr here).
  const std::vector<GswmClimatology> kEmptyForcing;
  const std::vector<GswmClimatology>& gswm =
      forcing.gswm != nullptr ? *forcing.gswm : kEmptyForcing;
  if (forcing.hough != nullptr && forcing.step_seconds <= 0) {
    return std::unexpected("UpdateLowerBoundary: Hough 步长非法");
  }
  // Background (181 K and zbound), or bgrddata override; then add components in
  // [mi_di, mi_sdi, nm_di, nm_sdi] order.
  auto boundary = AssembleLowerBoundary(nlon + 4, nlat, {});
  if (!boundary) {
    return std::unexpected(boundary.error());
  }
  if (forcing.bgrd != nullptr) {
    auto bg = InterpBgrddata(*forcing.bgrd, time.day, time.hour, time.minute,
                             time.second, nlon + 4);
    if (!bg) {
      return std::unexpected(bg.error());
    }
    boundary->tn = std::move(bg->t);
    boundary->un = std::move(bg->u);
    boundary->vn = std::move(bg->v);
    boundary->z = std::move(bg->z);
  }
  std::size_t gi = 0;
  for (int c = 0; c < 4; ++c) {
    if (forcing.gswm_present[static_cast<std::size_t>(c)]) {
      if (gi >= gswm.size()) {
        return std::unexpected("UpdateLowerBoundary: GSWM 分量与掩码不一致");
      }
      auto field = GswmOnModelGrid(gswm[gi], time.day, time.hour, time.minute,
                                   time.second);
      ++gi;
      if (!field) {
        return std::unexpected(field.error());
      }
      if (auto added = AddLowerBoundary(*field, &*boundary); !added) {
        return std::unexpected(added.error());
      }
      continue;
    }
    // File absent: mi components use Hough (in SABER/TIDI/CTMT mode use_* is false,
    // skipping all, matching goto 100); nm components have no Hough branch and are skipped.
    if (forcing.hough == nullptr) continue;
    const bool use =
        (c == 0) ? forcing.hough->use_diurnal : forcing.hough->use_semidiurnal;
    if (c < 2 && use) {
      const HoughProfiles& prof =
          (c == 0) ? forcing.hough->diurnal : forcing.hough->semidiurnal;
      AddHoughTide(prof, c == 1, forcing.iter_abs, forcing.step_seconds,
                   forcing.hough->co, nlon + 4, nlat, boundary->tn,
                   boundary->un, boundary->vn, boundary->z);
    }
  }
  *out = std::move(*boundary);
  return {};
}

std::expected<void, std::string> ApplyLowerBoundary(
    const LowerBoundary& boundary, const int lon0, const int lon1,
    const int lat0, const int lat1, ThermalWorkspace* work) {
  if (work == nullptr) {
    return std::unexpected("ApplyLowerBoundary: 工作区为空");
  }
  if (lon0 < 1 || lat0 < 1 || lon1 < lon0 || lat1 < lat0 ||
      lon1 > boundary.nlonp4 || lat1 > boundary.nlat) {
    return std::unexpected("ApplyLowerBoundary: 范围超出下边界场");
  }
  const std::size_t n =
      static_cast<std::size_t>(boundary.nlonp4) * boundary.nlat;
  if (boundary.tn.size() != n || boundary.un.size() != n ||
      boundary.vn.size() != n || boundary.z.size() != n) {
    return std::unexpected("ApplyLowerBoundary: 下边界数组尺寸不符");
  }
  for (int j = lat0; j <= lat1; ++j) {
    for (int i = lon0; i <= lon1; ++i) {
      const std::size_t index = static_cast<std::size_t>(i - 1) +
                                static_cast<std::size_t>(boundary.nlonp4) *
                                    static_cast<std::size_t>(j - 1);
      work->t_lbc(i, j) = boundary.tn[index];
      work->u_lbc(i, j) = boundary.un[index];
      work->v_lbc(i, j) = boundary.vn[index];
      work->z_lbc(i, j) = boundary.z[index];
    }
  }
  return {};
}

LoopHooks TemperatureHooks(const TemperatureStepConfig& config) {
  LoopHooks hooks;
  hooks.prepare = [config](int,
                           ModelTime time) -> std::expected<void, std::string> {
    if (config.boundary == nullptr) {
      return {};
    }
    if (config.grid == nullptr) {
      return std::unexpected("下边界更新缺少网格");
    }
    const std::vector<GswmClimatology> empty;
    const bool replace_gswm = config.saber != nullptr ||
                              config.tidi != nullptr || config.ctmt != nullptr;
    const std::vector<GswmClimatology>* tides =
        replace_gswm || config.tides == nullptr ? &empty : config.tides;
    ModelTime tide_time = time;
    const CalendarState calendar =
        CalendarOf(CalendarState{config.year, config.calendar_start_day},
                   time.day, config.calendar_advance > 0);
    tide_time.day = calendar.day;
    // Fortran iter (absolute step count) = converted from incremented time; Hough
    // complex exponentials use this rather than relative istep.
    // In SABER/TIDI/CTMT mode (goto 100), both GSWM and Hough are skipped: zero mask.
    const std::int64_t iter_abs =
        config.step_seconds > 0 ? time.Seconds() / config.step_seconds : 0;
    const std::array<bool, 4> present =
        replace_gswm ? std::array<bool, 4>{false, false, false, false}
                     : config.gswm_present;
    // Hough is also omitted in SABER/TIDI/CTMT mode (goto 100).
    const HoughTides* hough = replace_gswm ? nullptr : config.hough;
    const LowerBoundaryForcing forcing{
        tides, present, hough, config.step_seconds, iter_abs, config.bgrd};
    if (auto updated = UpdateLowerBoundary(forcing, config.grid->Nlon(),
                                           config.grid->Nlat(), tide_time,
                                           config.boundary);
        !updated) {
      return updated;
    }
    if (replace_gswm) {
      const int sample_year =
          config.calendar_start_day == 0 ? config.year : calendar.year;
      ModelTime saber_time = tide_time;
      if (config.calendar_advance <= 0 && config.calendar_start_day != 0) {
        saber_time.day = config.calendar_start_day;
      }
      if (config.saber != nullptr) {
        auto field = config.saber->At(sample_year, saber_time);
        if (!field) {
          return std::unexpected(field.error());
        }
        if (auto added = AddLowerBoundary(*field, config.boundary); !added) {
          return added;
        }
      }
      if (config.tidi != nullptr) {
        auto field = config.tidi->At(sample_year, saber_time);
        if (!field) {
          return std::unexpected(field.error());
        }
        if (auto added = AddLowerBoundary(*field, config.boundary); !added) {
          return added;
        }
      }
      if (config.ctmt != nullptr) {
        auto field =
            GswmOnModelGrid(*config.ctmt, tide_time.day, tide_time.hour,
                            tide_time.minute, tide_time.second);
        if (!field) {
          return std::unexpected(field.error());
        }
        if (auto added = AddLowerBoundary(*field, config.boundary); !added) {
          return added;
        }
      }
    }
    if (config.work == nullptr) {
      return {};
    }
    const int lon0 = config.domain == nullptr ? 1 : config.domain->Lon0();
    const int lon1 = config.domain == nullptr ? config.grid->Nlonp4()
                                              : config.domain->Lon1();
    const int lat0 = config.domain == nullptr ? 1 : config.domain->Lat0();
    const int lat1 =
        config.domain == nullptr ? config.grid->Nlat() : config.domain->Lat1();
    return ApplyLowerBoundary(*config.boundary, lon0, lon1, lat0, lat1,
                              config.work);
  };
  hooks.step = [config](int, ModelTime time,
                        State* state) -> std::expected<void, std::string> {
    DynamicsStepConfig step_config;
    step_config.constants = config.constants;
    step_config.grid = config.grid;
    step_config.domain = config.domain;
    step_config.ntask_lon = config.ntask_lon;
    step_config.ntask_lat = config.ntask_lat;
    const CalendarState cal =
        CalendarOf(CalendarState{config.year, config.calendar_start_day},
                   time.day, config.calendar_advance > 0);
    step_config.year = cal.year;
    ModelTime physics = time;
    physics.day = cal.day;
    step_config.day = physics.day;
    step_config.duff = config.duff;
    step_config.f107 =
        config.f107_now != nullptr ? *config.f107_now : config.f107;
    step_config.f107a =
        config.f107a_now != nullptr ? *config.f107a_now : config.f107a;
    step_config.joulefac = config.joulefac;
    step_config.see = config.see;
    step_config.ionosphere = config.ionosphere;
    step_config.nstep_sub = config.nstep_sub;
    step_config.oplus_scratch = config.oplus_scratch;
    step_config.oplus_magnetic = config.oplus_magnetic;
    step_config.physics = config.physics;
    step_config.sun = config.sun;
    step_config.helium_lap = config.helium_lap;
    step_config.eclipse = config.eclipse;
    step_config.saps = config.saps;
    step_config.kp = config.kp_now != nullptr ? *config.kp_now : config.kp;
    step_config.power =
        config.power_now != nullptr ? *config.power_now : config.power;
    step_config.ctpoten =
        config.ctpoten_now != nullptr ? *config.ctpoten_now : config.ctpoten;
    step_config.by_imf =
        config.by_imf_now != nullptr ? *config.by_imf_now : config.by_imf;
    step_config.potential_model = config.potential_model;
    step_config.aurora_geometry = config.aurora_geometry;
    step_config.amie = config.amie;
    step_config.gamera = config.gamera;
    if (config.high_lat != nullptr && config.high_lat->has_weimer_oval) {
      step_config.ctpoten = config.high_lat->ctpoten;
    }
    step_config.work = config.work;
    step_config.magnetic = config.magnetic;
    step_config.geometry = config.geometry;
    step_config.minor_n2d = config.minor_n2d;
    step_config.minor_n4s = config.minor_n4s;
    step_config.minor_no = config.minor_no;
    step_config.minor_ar = config.minor_ar;
    step_config.minor_scratch = config.minor_scratch;
    step_config.o2o_fs = config.o2o_fs;
    step_config.major_scratch = config.major_scratch;
    auto advanced = AdvanceDynamics(step_config, physics, state);
    if (!advanced) {
      return std::unexpected(advanced.error());
    }
    return {};
  };
  hooks.halo = [config](State* state) -> std::expected<void, std::string> {
    if (config.grid == nullptr || config.domain == nullptr) {
      return std::unexpected("晕区缺少网格或子域");
    }
    auto ok = FillHalos(*config.grid, *config.domain, config.ntask_lon,
                        config.ntask_lat, state);
    if (ok) {
      state->itp_halos_valid = true;
    }
    return ok;
  };
  return hooks;
}

}  // namespace tiegcm
