#ifndef TIEGCM_ELECTRODYNAMICS_DYNDIAG_H_
#define TIEGCM_ELECTRODYNAMICS_DYNDIAG_H_

#include <vector>

#include "field.h"
#include "state.h"

namespace tiegcm {

// Per-latitude kernel for dyndiag.F:54-236 (dynamo diagnostics under AMIE
// configuration). Called only when AMIE is active (iamie>0 gate at
// dynamics.F:839-851).
//
// sigma1/sigma2: ped/hall half-level columns (valid on lev0..lev1-1);
// z: geopotential height at itc; un/vn: neutral winds at itp; ui/vi: timeless
// ion velocities; qji_tn: ion Joule heating (full-column copy for qjoule_sec).
// mag: bmod (Gauss scale) and dipmag/sndec/csdec/sn2dec columns at this latitude,
// in model longitude order (mapped by caller via InteriorLon, avoiding Fortran's
// bmod_lat periodic stitching).
//
// Outputs 11 3D fields (top level nlevp1 holds column integrals, intermediate
// levels hold *1e-9 quantities -- mixing magnitudes verbatim as in Fortran;
// ped/hall top level is height-integrated conductance; qjoule top level is left
// unassigned in Fortran and 0 on the C++ side).
// At points with |sndip|<=0.1 (magnetic equator), 3D fields are written as 0
// (Fortran relies on stale module-array values, 0 on the first step; here the
// full column is rewritten each step with identical determinism), and column
// integrals accumulate only over levels passing the guard.
struct DyndiagMagColumn {
  std::vector<double> bmod, dipmag, sndec, csdec, sn2dec;  // length nlon
};

struct DyndiagSecOutputs {
  Field<3>* qamie_sec = nullptr;
  Field<3>* qwind_sec = nullptr;
  Field<3>* ped_sec = nullptr;
  Field<3>* hall_sec = nullptr;
  Field<3>* qjoule_sec = nullptr;
  Field<3>* work_sec = nullptr;
  Field<3>* wtot_sec = nullptr;
  Field<3>* fwindu_sec = nullptr;
  Field<3>* fwindv_sec = nullptr;
  Field<3>* famieu_sec = nullptr;
  Field<3>* famiev_sec = nullptr;
};

void DyndiagLatitude(const State& state, int itp, int itc,
                     const DyndiagMagColumn& mag, int lev0, int lev1,
                     int lon0, int lon1, int lat, const Field<3>& qji_tn,
                     DyndiagSecOutputs* out);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_DYNDIAG_H_
