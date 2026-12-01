#ifndef TIEGCM_COMPOSITION_MAJOR_SPECIES_H_
#define TIEGCM_COMPOSITION_MAJOR_SPECIES_H_

#include <functional>
#include <span>
#include <vector>

#include "comp_o2o.h"
#include "constants.h"
#include "domain.h"
#include "filter.h"
#include "grid.h"
#include "qinite.h"
#include "state.h"
#include "surface.h"
#include "workspace.h"

namespace tiegcm {

// comp (comp.F:2-1048) plus its two auxiliary routines advecl (1050-1076) and
// filter_o2o (1078-1158): implicit coupled chemistry-diffusion solve for major
// species O2/O/He.
//
// Same problem as minor, different shape: minor solves an independent tridiagonal
// per species, whereas comp solves a 3x3 **block** tridiagonal for the three
// major species—chemistry (the fs matrix) couples O2/O/He within each block so
// they cannot be solved separately. The solver is the hand-written Thomas sweep
// in comp.F:358-755, not blktri (which is the 2x2 version for duv in
// numerics/block_tridiagonal.cc).
//
// Both configuration branches are supported:
//   * calc_helium=0 -- disable non-escaping helium flux (flx_he=0 in
//     comp.F:129-131) and clamp he_upd/henm_upd back to pshelb at step end
//     (comp.F:923-926). Top-level exospheric flux correction still runs, with
//     each term multiplied by this 0.
//   * calc_helium=1 -- assemble flx_arg per comp.F:106-115, then call
//     helium_laplacian (spectral method from laplacian.F). Do not clamp to
//     pshelb at step end. Callers reject mismatched coefficient/model grids;
//     interp2d is not performed here.
//   * enforce_n2=false -- skips the N2 log-extrapolation block in
//     comp.F:990-1015, leaving parameter xnmbar **completely unread** (those
//     three lines are its only use in the entire tree). Tests assert this
//     property directly: modifying xnmbar must leave output bit-identical.
//
// Time levels match dynamics.F:960-978 line by line: tn/o2/o1/he/o2_nm/o1_nm/
// he_nm/w/mbar all read itp; hdo2/hdo1/hdhe are 3D fields written by hdif3 this
// step; fs is the coefficient matrix written by comp_o2o this step. Outputs
// write o2/o1/he and their *_nm at itc, **writing only lon0:lon1 x lat0:lat1**—
// Fortran's mp_periodic_f3d calls for o2_upd/o1_upd are commented out
// (comp.F:961-965), leaving halo filling to advance.F:501-502 on the next step,
// so halos are untouched here too. The sole exception is `he_upd = pshelb` at
// step end, which is a whole-array assignment covering halos and the top level
// (comp.F:923-926).

// All scratch needed for one comp step. The three upd fields are the only
// cross-latitude state between filter_o2o and time smoothing (Fortran operates
// directly on module arrays whose shape includes halos; the ring filter only
// reads/writes lon0:lon1 x lat0:lat1, so this halo-free shape is equivalent).
struct MajorSpeciesScratch {
  MajorSpeciesScratch(const Grid& grid, int lon0, int lon1, int lat0, int lat1);

  Field<3> o2_upd;  // (k, i, lat), solved O2 before filtering
  Field<3> o1_upd;
  Field<3> he_upd;

  // Assembled block-tridiagonal coefficients (pk/qk/rk/fk at the end of
  // comp.F:497-659: lower boundary folded into qk/fk with pk zeroed, upper
  // boundary folded via ratio from rk into qk with rk zeroed). Fortran keeps
  // these as scalar slots overwritten per level without saving copies; storing
  // a copy here is **solely** so unit tests can assemble the same coefficients
  // into a dense matrix and solve directly to cross-check the Thomas sweep—the
  // only way to independently verify the sweep itself (km/kp alternation, gama/zz
  // recurrence, top-level upd=0 seeding and ratio closure).
  // Overwritten per latitude, so after a call only the **last latitude**'s
  // coefficients remain.
  //
  // Copying these three (k,i,isp,m) shapes strides 57 doubles per write,
  // accounting for ~18% of the main height-loop time while model stepping never
  // reads them. Disabled by default; only dense-matrix unit tests set true.
  Field<4> block_p;  // (k, i, row, col)
  Field<4> block_q;
  Field<4> block_r;
  Field<3> block_f;  // (k, i, row)
  bool keep_blocks = false;

  // Cross-step reusable work buffers to avoid frequent per-step/per-level allocation and zeroing.
  Field<4> gama;
  Field<3> zz, upd, diff_fac, eddyp, eddyq, eddyr;
  Field<4> ak;
  Field<3> ep, pk, qk, rk, wkm1, fk, wkv1, ps0;
  Surface flx_he_field, flx_arg;
  std::vector<double> wks1, wks3, wks4, embar0, dfactor, flx00, alpha22,
      alpha23, alpha32, alpha33, wsp_a, wsr_a, wsq_a, epm, epp, flx_he;
  std::vector<double> o2_advec, o1_advec, he_advec, o2nm_smooth, o1nm_smooth,
      henm_smooth, fscol;
  std::vector<double> g_ek, g_ek1, g_tn0, g_tn1, g_o20, g_o21, g_o10, g_o11,
      g_he0, g_he1;
  std::vector<double> n2col, xncol, zpcol;
};

// External inputs required to advance major species. Same injection pattern as
// MinorEnvironment: ring filter and halo exchange are provided by orchestration;
// composition does not touch MPI.
struct MajorSpeciesEnvironment {
  const DerivedConstants* constants;
  const Grid* grid;
  const Domain* domain;
  int ntask_lon = 1;
  int ntask_lat = 1;
  // Full-ring longitude gather required by filter_o2o. comp.F:1132 calls
  // ringfilter(fik,lev0,lev1,**1**,'O2O',j)—order is 1, not 3 as in
  // dt/duv/minor. Using 3 would not error, it would simply over-damp polar
  // noise in O2/O1 by two extra orders.
  GlobalRingFilter filter;
  // bndcmp matrices from lbc.F:525-593, `use lbc,only: b,fb,pshelb` at comp.F:19.
  SpeciesBoundary boundary;
  // tlbc from comp.F:20 (previous-step lower boundary temperature). Used in
  // three places: the k==lev0 branch of diff_fac, thermal diffusion in the lower
  // boundary term of ep(i,ihe), and (t00/tlbc)^0.25 in wks1.
  const Surface* tlbc = nullptr;
  // When calc_helium=1, helium_laplacian transforms flx_arg into flx_he. When
  // false, it is not called, flux stays 0, and helium is still clamped to pshelb.
  bool calc_helium = false;
  std::function<void(const Surface& arg, Surface* out)> helium_laplacian;
  // Day of year 1..366 (Fortran iday): eddy diffusion background table lookup when eddy_dif>0.
  int day;
  // N2 high-altitude log extrapolation (input.physics.enforce_n2, defaults to false matching Fortran).
  bool enforce_n2 = false;
};

void AdvanceMajorSpecies(const MajorSpeciesEnvironment& env,
                         const MajorChemistry& fs, MajorSpeciesScratch* scratch,
                         const ThermalWorkspace& work, State* state);

// Column kernel for enforce_n2 (comp.F:990-1015), exposed for unit tests to
// verify the formula directly; production path uses AdvanceMajorSpecies. n2
// holds clamped column values and is updated in place; xnmbar/zpmid share the
// same 0-based indexing as n2 (i.e. k-lev0); dz is the log-pressure spacing.
void EnforceN2Column(std::span<double> n2, std::span<const double> xnmbar,
                     std::span<const double> zpmid, double dz, double rinv,
                     int lev0, int lev1);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_MAJOR_SPECIES_H_
