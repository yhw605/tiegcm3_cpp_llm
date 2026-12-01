#ifndef TIEGCM_COMPOSITION_QJOULE_H_
#define TIEGCM_COMPOSITION_QJOULE_H_

#include "constants.h"
#include "field.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// 3D slice version of qjoule_tn (qjoule.F:92-185), for closed-form unit tests
// on synthetic columns. Ion velocities and lam1 are on interface levels;
// neutral winds and scale height are on midpoints. Top level is not written.
// Namelist default for joulefac is 1.5. Production path uses
// JouleHeatingNeutral below, matching arithmetic line by line.
void JouleHeating(const Field<3>& un, const Field<3>& vn, const Field<3>& omega,
                  const Field<3>& ui, const Field<3>& vi, const Field<3>& wi,
                  const Field<3>& lam1, const Field<3>& scht, int lev0,
                  int lev1, int lon0, int lon1, int lat, double joulefac,
                  Field<3>* qji_tn);

// Production entry point for qjoule_tn: Joule heating of neutral temperature,
// writing work->qji_tn; `dt` adds it into `total_heat` separately outside
// `qtotal` (dt.F:196). Matches the per-latitude call at dynamics.F:812-829,
// after hdif3 (794) and before dt (857), **ungated by any switch**.
//
// un/vn/omega/scht use `time_level` — Fortran passes `itp`, i.e., the **previous**
// step's swdot result, not `itc` just written by swdot in this step (dt and duv
// use `itc`). ui/vi/wi and lam1 are time-independent 3D fields. Loops only over
// lon0:lon1 without touching halos, so no MPI communication is needed.
//
// Under the E=0 degraded configuration, ui/vi/wi are identically 0, yet qji_tn
// is nonzero: (0-un)^2, (0-vn)^2, and (0-(-H*omega))^2 remain, and lam1 holds
// real values from WP3-2 onward.
void JouleHeatingNeutral(const State& input, int time_level, int lev0, int lev1,
                         int lon0, int lon1, int lat, double joulefac,
                         ThermalWorkspace* work);

// qjoule_ti (qjoule.F:9-90): ion Joule heating fed into settei. Matches the
// per-latitude call at dynamics.F:692. Neutral winds un/vn, vertical velocity
// omega, mean molecular weight mbar, scale height scht, and O+/O2+ all take
// `time_level` (Fortran passes itp); ui/vi/wi/lam1 and minor ions
// nplus/n2p/nop are time-independent 3D fields. Outputs go into work->qji_ti
// up to lev1-1 only (top level undefined). Loops over lon0:lon1 and lat0:lat1
// without touching halos, so no MPI is involved.
//
// Under the E=0 degraded configuration, ui/vi/wi are identically 0 (ionvel
// computes pure E x B / B^2 drift), yet qji_ti is nonzero: neutral wind terms
// (0-u_n)^2 and mfac*lambda_1 remain, which settei's ion temperature needs.
void JouleHeatingIon(const DerivedConstants& constants, const State& input,
                     int time_level, int lev0, int lev1, int lon0, int lon1,
                     int lat0, int lat1, ThermalWorkspace* work);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_QJOULE_H_
