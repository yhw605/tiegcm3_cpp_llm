#ifndef TIEGCM_COMPOSITION_MINOR_SPECIES_H_
#define TIEGCM_COMPOSITION_MINOR_SPECIES_H_

#include <array>
#include <vector>

#include "constants.h"
#include "domain.h"
#include "filter.h"
#include "grid.h"
#include "qinite.h"
#include "state.h"
#include "surface.h"

namespace tiegcm {

// Advancement kernel from minor.F. Minor species in Fortran follow a
// "one kernel + per-species module state" pattern: comp_<sp> writes the species'
// sources/sinks and BCs (<sp>_module), and minor_<sp> passes those module arrays
// and species constants to minor. We preserve the same structure: MinorSpeciesData
// holds one species' module arrays, and AdvanceMinor corresponds to minor.F:2-619
// plus filter_minor (621-702).
//
// Time levels match Fortran line-by-line: input composition, eddy-diffusion omega,
// and the species being advanced all use time_level (itp passed from dynamics.F),
// except omega in minor takes the itc level already written by swdot in this step
// (dynamics.F:497), unlike qjoule_tn which uses itp. Output writes interior and
// periodic columns at output_level (itc); latitude halos are untouched (Fortran
// also writes only lon0:lon1 and the four periodic columns).

// Static parameters for one species (constants from the comp_<sp>.F module).
struct MinorSpecies {
  // Species name is used only for diagnostics and readability; Fortran passes it
  // to ringfilter to select the reconstruction branch, and since no minor species
  // is 'OPLUS', all take kLinear.
  const char* name;
  double rmx;  // Species molecular weight rmass_<sp>
  double
      alfax;  // Thermal diffusion factor alfa_<sp> (among the four, only N2D is 0., see comp_n2d.F:27)
  std::array<double, 4> phix;  // Mutual diffusion coefficient vector phi_<sp>(4)
};

// Module arrays <sp>_prod / <sp>_loss / <sp>_lbc / <sp>_ubc from Fortran
// (allocated in comp_n2d.F:19-23). prod/loss are allocated *without* halos in
// Fortran, so we do the same: indices (k, i, lat) with k in 1..nlevp1,
// i in lon0..lon1, lat in lat0..lat1. The first index of lbc is the three BC
// coefficients A/B/C (Fortran (i,1:3,lat)), stored here as (component, i, lat) with component 1..3.
struct MinorSpeciesData {
  MinorSpeciesData(const Grid& grid, int lon0, int lon1, int lat0, int lat1);

  Field<3> prod;
  Field<3> loss;
  Field<3> lbc;
  Surface ubc;
};

// Scratch buffers for a single minor species advance. In Fortran these are local
// arrays in minor with identical shapes (ftm1_jdif has +-2 halos for periodic
// columns and longitude exchange; the rest have no halos).
struct MinorScratch {
  MinorScratch(const Grid& grid, int lon0, int lon1, int lat0, int lat1);

  void BeginStepCache() {
    use_step_cache = true;
    step_cache_ready = false;
  }
  void EndStepCache() {
    use_step_cache = false;
    step_cache_ready = false;
  }

  Field<3> ftm1_jdif;    // minor.F:106-107, with longitude and latitude halos
  Field<3> ftm1_smooth;  // minor.F:103-104
  Field<3> f_out;        // Solved itc level, halo-shaped; written back to State on interior columns
  Field<3> f_tm1_out;    // Time-smoothed n-1 level

  // Neutral fields and inversion products shared across the four minor species (N2D/N4S/NO/AR) within a step (flat per-latitude storage).
  bool use_step_cache = false;
  bool step_cache_ready = false;
  int cache_nlat = 0;
  int cache_count = 0;
  int cache_nlon = 0;
  std::vector<double> c_pso2, c_pso1, c_pshe, c_dmdz_raw, c_dmdz, c_xmbar_k;
  std::vector<double> c_w0, c_w1, c_w2, c_ax_base, c_tni, c_eddyp, c_eddyq,
      c_eddyr, c_dfactor;
};

// External context required to advance one species. Ring filtering and halo
// exchanges are injected by the driver—minor itself must not touch MPI (doc 14 §1.1).
struct MinorEnvironment {
  const DerivedConstants* constants;
  const Grid* grid;
  const Domain* domain;
  int ntask_lon = 1;
  int ntask_lat = 1;
  // Global longitude gather required by filter_minor, using the same callback
  // mechanism as dt/duv/oplus; called here with order 3 and kLinear.
  GlobalRingFilter filter;
  // bndcmp matrix from lbc.F:525-593 (computed once in init_lbc, constant thereafter).
  SpeciesBoundary boundary;
  // `use fields_module,only: tlbc` from minor.F:20 — lower-boundary temperature
  // at the **previous** step, used for interface temperature tni(lev0). In C++
  // this lives in ThermalWorkspace (populated by ReadSource and rotated by dt at
  // the end of each step), so it is passed as a pointer rather than a copy.
  const Surface* tlbc = nullptr;
  // Day of year 1..366 (Fortran iday): when eddy_dif > 0, eddy diffusion background is table-interpolated by day.
  int day;
};

// Advance the species field in `state`: fcomp is the species itself (n2d/n4s/no/ar
// in Fortran), and fcomp_nm is its n-1 level (*_nm in fields.F). Both read itp and write itc.
void AdvanceMinor(const MinorEnvironment& env, const MinorSpecies& species,
                  const MinorSpeciesData& data, MinorScratch* scratch,
                  Field<4>* fcomp, Field<4>* fcomp_nm, State* state);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_MINOR_SPECIES_H_
