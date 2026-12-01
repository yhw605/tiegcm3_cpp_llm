#ifndef TIEGCM_COMPOSITION_OPLUS_H_
#define TIEGCM_COMPOSITION_OPLUS_H_

#include "constants.h"
#include "domain.h"
#include "field.h"
#include "filter.h"
#include "grid.h"
#include "input.h"
#include "state.h"
#include "surface.h"
#include "workspace.h"

namespace tiegcm {

// Port of oplus.F. 3D O+ transport subcycles `nstep_sub` times per physical step,
// with coefficients computed once outside the subcycle loop (that is the intent
// of the rewrite in oplus.F:17-20). Thus this file maps prep/smooth/iterate/
// post/calc_terms/filter_op 1-to-1 to the six functions below, with loop nesting
// and line references aligned directly with the Fortran source.
//
// Units match Fortran (cgs: cm, s, K, Gauss, cm^-3).

// Copy of magdyn-derived magnetic fields sliced to the index ranges required by
// oplus, corresponding to `use magfield_module` at oplus.F:194. Fortran's
// bx/by/bz/bmod2/rlatm/dipmag/sndec/csdec are **global** module arrays
// (nlonp4, -1:nlat+2), not per-task subdomains — magdyn loops over the full
// grid j=1:nlat, i=1:nlon (magfield.F:122-143) and every task holds a copy.
// Stored globally here as well: interior column i maps to model longitude i+2,
// the first/last two periodic columns are copied per magfield.F:160-178, and
// the outer two latitude rings of bx/by/bz/bmod2 take antipodal points with
// negated bx/by per magfield.F:145-156 (only oplus's divb needs by(i,lat±1) on
// those two rings).
//
// Constant throughout the run (apxparm+magdyn run only once), assembled once at
// the configuration layer rather than per-step workspace. Sampling functions live
// in driver (which sees both the magnetic grid and model-longitude mapping,
// avoiding an upward dependency from composition).
struct OplusMagnetic {
  OplusMagnetic() = default;
  explicit OplusMagnetic(const Grid& grid);

  Surface bx, by, bz, bmod2;                   // (1:nlonp4, -1:nlat+2)
  Surface rlatm, rlonm, dipmag, sndec, csdec;  // (1:nlonp4, 1:nlat)
};

// Persistent workspace for oplus: local arrays in oplus.F that survive across
// latitude bands and substeps, with shapes matching the source declarations:
// halo fields are (1:nlevp1, lon0-2:lon1+2, lat0-2:lat1+2), and interior fields
// are (1:nlevp1, lon0:lon1, lat0:lat1). Under a single-process 57-level x
// 148-column layout each field is ~5 MB (~360 MB total); Fortran's automatic
// arrays allocate even more (~60 fields per oplus call), so this adds no new
// overhead and avoids per-step page-table faults by keeping them resident for
// the run.
struct OplusScratch {
  OplusScratch(const Grid& grid, int lon0, int lon1, int lat0, int lat1);

  // Allocate tpop/bvel/bdotdh_opj on demand only for np>1 IterateOplusCore or
  // diagnostic paths.
  void EnsureIterFields();
  // Allocate 35 diagnostic 3D fields on demand only when PrepOplus/IterateOplus
  // (diagnostic/unit-test entry points) are explicitly called; never triggered
  // on the production AdvanceOplus path, saving ~180 MB per rank.
  void EnsureDiag();

  int nlevp1 = 0;
  int lon0 = 0;
  int lon1 = 0;
  int lat0 = 0;
  int lat1 = 0;
  bool iter_ready = false;
  bool diag_ready = false;

  // 2D outputs of prep_oplus (oplus.F:221-223). opflux is its local phi*a.
  Surface dvb, ubcrhs, lbcrhs, opflux;

  // 3D outputs of prep_oplus (oplus.F:226-237). xiop2p/xiop2d are not here — they
  // are State members, whose dummy arguments at oplus.F:233 correspond directly
  // to dynamics.F:347-348.
  Field<3> tp, dj, bdotu, op_prod, op_loss;
  Field<3> diffp, diffq, diffr, driftp, driftq, driftr, windp, windq, windr;
  Field<3> p_coeff, q_coeff, r_coeff;

  // Locals in prep_oplus (oplus.F:263-267). tr/vni and the five number
  // densities are computed in a single k loop and then read only in interior
  // loops, so they keep halo shapes as in the source.
  Field<3> tr, vni, djbz;
  Field<3> o2_cm3, o1_cm3, he_cm3, n2_cm3, n2d_cm3;

  // Interior-loop locals in prep_oplus (oplus.F:251-262).
  Field<3> hdz, hdzi, tp1, djint, tphdz1, tphdz0;
  Field<3> bdotdh_djbz, bdotdh_djbz2, divbz, hdzmbz, hdzpbz;
  Field<3> djint_tphdz0, djint_tphdz1, djint_tphdz0_1, djint_tphdz1_1;
  Field<3> bdotu_m1, bdotu_p1, wii;

  // Substep state of the oplus driver (oplus.F:73-75).
  Field<3> op_sub, optm1_sub, opout_sub, optm1out_sub;
  Field<3> optm1_smooth, optm1_smooth1;

  // Locals and outputs of iterate_oplus (oplus.F:753-770). `explicit` is a C++
  // keyword, renamed to `explicit_rhs`. Halo-shaped fields are needed because
  // bdotdh and vdotn_h read i±1/lat±1; bdotdh_op/bdotdh_diff write interior
  // points only (matching Fortran's `ans` shape).
  // `uii/vii/dbdotdh_opjdz/bdzdvb_op` used to be four full-field arrays here,
  // now locals inside the explicit-term loop (unused elsewhere; §6.87).
  Field<3> tpop, bvel, dtpopdz, diffj, bdotdh_opj, opb;
  Field<3> diffexp, vdotn_h, bdotdh_bvel;
  Field<3> bdotdh_op, bdotdh_diff, explicit_rhs;

  // Factorized tridiagonal coefficients reused across substeps in AdvanceOplus
  // (1/w1 and w2 = c/w1).
  Field<3> tri_inv_w1, tri_w2;
};

// Environment for one oplus call. lev0/lev1 are omitted: dynamics.F:351 passes
// 1, nlevp1, and all six routines always traverse the full vertical column.
struct OplusEnvironment {
  const DerivedConstants& constants;
  const Grid& grid;
  const Domain& domain;
  int ntask_lon = 1;
  int ntask_lat = 1;
  // NSTEP_SUB from input.F and the seven O+ namelist keys (including COLFAC).
  int nstep_sub = 1;
  IonosphereSpec ionosphere;
};

// bdotdh (oplus.F:1069-1104): ans = (B(H) dot DEL(H)) of scale*phi. Central
// differences need phij at i±1 and lat±1, so input has halos while output
// writes interior points only (Fortran declares ans as
// (lev0:lev1,lon0:lon1,lat0:lat1)). `scale` corresponds to the Fortran
// temporary created when passing `2.*tpop` at oplus.F:818 — multiplying by a
// power of 2 preserves every bit of rounding.
void Bdotdh(const OplusEnvironment& env, const OplusMagnetic& magnetic,
            const Field<3>& phij, Field<3>* ans, double scale);

// prep_oplus (oplus.F:170-637): computes all coefficients once per physical
// step, shared across the substeps. Writes coefficients and intermediates in
// `scratch`, as well as `xiop2p`/`xiop2d` in `state` (oplus.F:497-511).
void PrepOplus(const OplusEnvironment& env, const OplusMagnetic& magnetic,
               const ThermalWorkspace& work, OplusScratch* scratch,
               State* state);

// smooth_oplus (oplus.F:639-708): applies two-pass Shapiro smoothing (latitude
// first, then longitude) to optm1_smooth from optm1_sub, with damping factor
// shapiro/nstep_sub.
void SmoothOplus(const OplusEnvironment& env, OplusScratch* scratch);

// iterate_oplus (oplus.F:710-963): explicit terms + tridiagonal solve to
// produce one substep's opout_sub. Reads ui/vi and scht(itp) from `state`;
// writes diffj/diffexp/vdotn_h/bdotdh_bvel/bdotdh_* in `scratch`.
void IterateOplus(const OplusEnvironment& env, const OplusMagnetic& magnetic,
                  const State& state, OplusScratch* scratch);

// calc_terms (oplus.F:1106-1205): called once on the final substep, producing
// `fe` and `fn` in `state`. Remaining terms (wd/fa/dopdt/three sums) are
// addfld breakdown diagnostics to be wired in WP6.
// xnmbar reads itp, matching the time level of the dynamics.F:325-351 inputs.
void CalcTerms(const OplusEnvironment& env, const OplusMagnetic& magnetic,
               OplusScratch* scratch, State* state);

// post_oplus (oplus.F:965-1067): smooth O+ lower floor, non-negativity clamp,
// and time smoothing. Writes back opout_sub/optm1out_sub in `scratch`.
void PostOplus(const OplusEnvironment& env, const OplusMagnetic& magnetic,
               OplusScratch* scratch);

// oplus (oplus.F:26-168): one physical step. Copies itp level of op/op_nm
// (including halos) into substep state at entry, loops nstep_sub times, and
// writes itc level of op/op_nm in `state` (including halos, oplus.F:159-166).
// op_filter is the global longitude ring filter required by filter_op (order 3,
// kOplus), using the same injection mechanism as dt/duv.
void AdvanceOplus(const OplusEnvironment& env, const OplusMagnetic& magnetic,
                  const GlobalRingFilter& op_filter,
                  const ThermalWorkspace& work, OplusScratch* scratch,
                  State* state);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_OPLUS_H_
