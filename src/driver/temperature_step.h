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

// GSWM/Hough lower-boundary component assembly (lbc.F tuvz_lbc order):
// iterate [mi_di, mi_sdi, nm_di, nm_sdi] component by component -- add GSWM
// if the file is present, otherwise add Hough for mi components (in
// SABER/TIDI/CTMT mode Hough is skipped entirely, goto 100). Addition order
// matches Fortran component-wise so mixed setups (partial files + partial
// Hough) have zero ULP discrepancy.
struct LowerBoundaryForcing {
  // Present-file subset in file order (LoadGswmFiles skips empty paths, preserving order).
  const std::vector<GswmClimatology>* gswm = nullptr;
  // Presence mask for [mi_di, mi_sdi, nm_di, nm_sdi].
  std::array<bool, 4> gswm_present = {false, false, false, false};
  // Hough profiles built at init (nullable). See HoughTides for use_*.
  const HoughTides* hough = nullptr;
  // Step size (= Fortran step/dt) and absolute step count (Fortran iter,
  // starting from day 0: time.Seconds()/step_seconds) for Hough complex exponentials.
  int step_seconds = 0;
  std::int64_t iter_abs = 0;
  // Background lower-boundary table (bgrd_data.F, loaded once). When non-null,
  // replaces constant background (overwriting t_lbc=...), then GSWM/Hough are added
  // as usual. Placed at the end with a default so existing callers need no changes.
  const BgrdTable* bgrd = nullptr;
};

// Interpolate loaded GSWM climatology to time and add into tuvz_lbc.
// When tides are empty, only background (181 K and zbound) is set. nlon and nlat are interior grid counts.
[[nodiscard]] std::expected<void, std::string> UpdateLowerBoundary(
    const LowerBoundaryForcing& forcing, int nlon, int nlat,
    const ModelTime& time, LowerBoundary* out);

// Write current-step T/U/V/Z into t_lbc, u_lbc, v_lbc, z_lbc. Does not modify
// tlbc, ulbc, vlbc: those three hold the previous-step lower boundary and are updated from t_lbc at the end of dt.
[[nodiscard]] std::expected<void, std::string> ApplyLowerBoundary(
    const LowerBoundary& boundary, int lon0, int lon1, int lat0, int lat1,
    ThermalWorkspace* work);

// Main-loop hooks. prepare updates *boundary and, when work is non-null, writes new t_lbc etc.
// step calls AdvanceDynamics (the orchestration entry of dynamics.F; see dynamics_step.h).
// halo fills the new itp after index swap.
// Pointers must remain valid until RunTimeLoop returns.
// Electric potential and dynamo are not invoked here: geographic E-field and Weimer FAC are not yet wired into this step.
struct TemperatureStepConfig {
  const DerivedConstants* constants = nullptr;
  const Grid* grid = nullptr;
  const Domain* domain = nullptr;
  int ntask_lon = 1;
  int ntask_lat = 1;
  int year = 0;
  // 0 means time.day is already the physical day-of-year (used by unit tests, no wrap).
  // RunModel sets namelist start_day and calendar.advance: when advance>0,
  // the main loop wraps ModelTime.day past year-end into next year's DOY before passing to GSWM and dynamics.
  int calendar_start_day = 0;
  int calendar_advance = 0;
  double f107 = 0;
  double f107a = 0;
  // Joule heating multiplier (input.forcing.joulefac, namelist default 1.5), passed straight to dynamics.
  double joulefac = 1.5;
  // Input::ionosphere and Input::nstep_sub, plus persistent oplus scratch and full-grid magnetic field,
  // forwarded together to DynamicsStepConfig.
  IonosphereSpec ionosphere;
  int nstep_sub = 10;
  OplusScratch* oplus_scratch = nullptr;
  const OplusMagnetic* oplus_magnetic = nullptr;
  PhysicsSpec physics;
  // Forwarded to DynamicsStepConfig; used only when physics.aurora is enabled.
  const SunLocation* sun = nullptr;
  const SpectralLaplacian* helium_lap = nullptr;
  EclipseCatalog* eclipse = nullptr;
  const SapsTable* saps = nullptr;
  double kp = 1.0e36;
  double power = 0;
  double ctpoten = 0;
  double by_imf = 0;
  // When non-null, read each step from these two addresses. prepare first interpolates the IMF time series or file there.
  const double* power_now = nullptr;
  const double* by_imf_now = nullptr;
  // When non-null, use GPI-filled indices for this step instead of the constant JSON values.
  const double* f107_now = nullptr;
  const double* f107a_now = nullptr;
  const double* ctpoten_now = nullptr;
  const double* kp_now = nullptr;
  std::string potential_model;
  // Points to this step's mutable Weimer result; prepare populates it before dynamics.
  const HighLatOutput* high_lat = nullptr;
  const AuroraGeometry* aurora_geometry = nullptr;
  // Points to this step's getamie result; prepare populates it before dynamics.
  const AmieSample* amie = nullptr;
  const MageImport* gamera = nullptr;
  const std::vector<GswmClimatology>* tides = nullptr;
  // Presence mask [mi_di, mi_sdi, nm_di, nm_sdi] (file order) for interleaving Hough.
  std::array<bool, 4> gswm_present = {false, false, false, false};
  // Hough profiles built at init (nullable) and step size. prepare interleaves GSWM/Hough
  // according to LowerBoundaryForcing.
  const HoughTides* hough = nullptr;
  int step_seconds = 0;
  // N(2D)+O2 rate switch (input.duff, default false); prepare forwards it verbatim to dynamics.
  bool duff = false;
  // Background lower-boundary table (bgrd_data.F, loaded once). When non-null, replaces constant background,
  // then GSWM/Hough are added as usual (only SABER/TIDI/CTMT skip the middle stage).
  const BgrdTable* bgrd = nullptr;
  // When any is non-null, skip GSWM (goto 100 in lbc.F). SABER and TIDI may coexist;
  // CTMT is used alone. Pointers must remain valid until RunTimeLoop returns.
  const SaberSeries* saber = nullptr;
  const TidiSeries* tidi = nullptr;
  const GswmClimatology* ctmt = nullptr;
  // SEE solar flux table (soldata.F), forwarded to DynamicsStepConfig. Pointer must
  // remain valid until RunTimeLoop returns.
  const SeeTable* see = nullptr;
  LowerBoundary* boundary = nullptr;
  ThermalWorkspace* work = nullptr;
  const MagFieldDerived* magnetic = nullptr;
  const MagneticGeometry* geometry = nullptr;
  // The seven WP4/WP5 scratch buffers. They are not optional optimizations:
  // Fortran stores minor-species sources/sinks in their own modules
  // (comp_n2d.F:19-23, comp_n4s.F:27-31, comp_no.F:15-19, comp_ar.F:18-22), fs in
  // chemrates_module (chemrates.F:84/154), and the three upd fields live between
  // filter_o2o and time smoothing in comp (comp.F:52-79) -- all spanning multiple
  // per-latitude calls within one step, so the assembly layer owns them.
  // AdvanceDynamics rejects null for any of them (doc 20 §6.16/§6.20/§6.21), so if
  // even one is missing, the main loop's hooks.step fails immediately at the guard.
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
