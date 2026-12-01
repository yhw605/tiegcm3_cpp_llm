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

// Copy magdyn interior derived fields onto the full-grid shape used by oplus
// (periodic columns and the two outermost latitude rows).
// Matches Fortran magfield_module: bx/by/bz/bmod2 on (nlonp4,-1:nlat+2), where
// interior column i maps to model longitude i+2 (magfield.F:122-131), periodic
// columns are copied per magfield.F:160-178, and latitude rows j=-1,0,nlat+1,nlat+2
// take antipodal points with sign-flipped bx/by per magfield.F:145-156.
// Executed once per run (same as apxparm+magdyn), so do not place in per-step scratch.
[[nodiscard]] OplusMagnetic SampleOplusMagnetic(
    const Grid& grid, const MagFieldDerived& magnetic);

// Orchestration entry point for one dynamics.F physics step.
struct DynamicsStepConfig {
  const DerivedConstants* constants = nullptr;
  const Grid* grid = nullptr;
  const Domain* domain = nullptr;
  int ntask_lon = 1;
  int ntask_lat = 1;
  int year = 0;
  // Day of year 1..366 (Fortran iday): used for eddy diffusion background table
  // lookup when eddy_dif>0. Folded from physics.day by temperature_step's
  // prepare. Intentionally left without a default so omitted call sites fail to
  // compile (day=0 would clamp to Jan 1 and silently use the wrong day).
  int day;
  // N(2D)+O2 rate switch (input.duff; default false matches Fortran .false.).
  bool duff = false;
  double f107 = 0;
  double f107a = 0;
  // Joule heating multiplier (input.forcing.joulefac, namelist default 1.5).
  double joulefac = 1.5;
  PhysicsSpec physics;
  // Auroral oval external forcing. power/ctpoten come from JSON forcing; by_imf
  // is 0 under HEELIS when BY is omitted from namelist (input.F:2145-2148).
  // Clamps by when potential_model is "HEELIS". sun is this step's sunloc
  // result; aurora uses its dipole longitude as sunlons. These four are unread
  // when aurora is false.
  const SunLocation* sun = nullptr;
  // Used for horizontal Laplacian of flx_arg when calc_helium=1. Rejected if null.
  // Performs interp2d internally if coefficient grid differs from model grid.
  const SpectralLaplacian* helium_lap = nullptr;
  // doEclipse. Null skips solar heating scaling. Catalog persists circumferential state across steps and is caller-owned.
  EclipseCatalog* eclipse = nullptr;
  const SapsTable* saps = nullptr;
  double kp = 1.0e36;
  double power = 0;
  double ctpoten = 0;
  double by_imf = 0;
  std::string potential_model;
  // Weimer oval for this step. If null, aurora uses only aurora_cons.
  const AuroraGeometry* aurora_geometry = nullptr;
  // This step's getamie sample. When active is false, aurora leaves alfa/flux unchanged.
  const AmieSample* amie = nullptr;
  // import_mage result. When null, aurora does not read geng/gflx.
  const MageImport* gamera = nullptr;
  ThermalWorkspace* work = nullptr;
  // Derived magnetic field from magdyn (apxparm at tgcm.F:91 + magdyn at
  // tgcm.F:125; computed once per run with epoch fixed to start_year+start_day/366).
  // lamdas is already wired to it, so computation cannot proceed without it;
  // configuration layer must assemble and pass it explicitly.
  const MagFieldDerived* magnetic = nullptr;
  // rjac and raw Gauss components needed by ionvel. Required when dynamo is true; unread when false.
  const MagneticGeometry* geometry = nullptr;
  // Four oplus components: the seven O+ namelist keys plus COLFAC, substep count,
  // its persistent scratch, and full-grid sampled magnetic field. NSTEP_SUB comes
  // from Input::nstep_sub (input.F:616 default 10); COLFAC is shared between
  // lamdas and oplus via IonosphereSpec::colfac so there is no duplicate copy.
  // Execution is rejected if scratch or magnetic field is missing (same reason as magnetic).
  IonosphereSpec ionosphere;
  int nstep_sub = 10;
  OplusScratch* oplus_scratch = nullptr;
  const OplusMagnetic* oplus_magnetic = nullptr;
  // SEE solar flux table (soldata.F). When non-null, this step's spectrum is
  // interpolated from it instead of EUVAC; null preserves legacy behavior.
  // Caller owns the table for the whole run.
  const SeeTable* see = nullptr;
  // Minor species for WP4. Fortran keeps each species' sources/sinks and
  // boundary data in its own module (comp_n2d.F:19-23, comp_n4s.F:27-31,
  // comp_no.F:15-19, comp_ar.F:18-22), while minor's local arrays are reused
  // serially across species (the kernel completely overwrites every scratch it
  // reads); hence one MinorSpeciesData per species and one shared MinorScratch.
  // Any wired species must be non-null or execution is rejected (same reason as
  // magnetic/oplus_magnetic).
  MinorSpeciesData* minor_n2d = nullptr;
  MinorSpeciesData* minor_n4s = nullptr;
  MinorSpeciesData* minor_no = nullptr;
  MinorSpeciesData* minor_ar = nullptr;
  MinorScratch* minor_scratch = nullptr;
  // Major-species chemistry coefficients fs for WP5. Fortran stores it in
  // chemrates_module, allocated by chemrates (chemrates.F:154), populated by
  // comp_o2o, and read by comp—surviving across the per-latitude loops of those
  // two calls—so it is held by the orchestration layer rather than local to comp_o2o.
  MajorChemistry* o2o_fs = nullptr;
  // Solver scratch for comp (per-latitude shape of the three upd fields +
  // assembled block coefficients). Same handling as MinorScratch: local arrays in
  // Fortran comp, needed between filter_o2o and time smoothing.
  MajorSpeciesScratch* major_scratch = nullptr;
};

struct DynamicsStep {
  double temperature_max_relative_residual = 0;
  double wind_max_relative_residual = 0;
};

// Advance one physics step in dynamics.F order; unported items are annotated
// per target in the .cc file. Rejects if physics.dynamo is true. Requires a
// spectral Laplacian matching the model grid when physics.calc_helium is true.
// Requires this step's subsolar point when physics.aurora is true.
[[nodiscard]] std::expected<DynamicsStep, std::string> AdvanceDynamics(
    const DynamicsStepConfig& config, ModelTime time, State* state);

}  // namespace tiegcm

#endif  // TIEGCM_DRIVER_DYNAMICS_STEP_H_
