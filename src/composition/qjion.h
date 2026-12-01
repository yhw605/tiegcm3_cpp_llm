#ifndef TIEGCM_COMPOSITION_QJION_H_
#define TIEGCM_COMPOSITION_QJION_H_

#include "constants.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// qjion.F: contribution of ion chemistry to neutral gas heating (and O2
// dissociation), **accumulated** onto work->qtotal already populated by
// qrj/qinite (qjion.F:11 comment: modifies Q, all others are inputs).
// Corresponds to the per-latitude calls in dynamics.F:665-684, ordered after
// elden (371) and before settei (715), because it reads 3D n2p/nplus/nop just
// written by elden and xiop2p/xiop2d from oplus.
//
// Time levels match Fortran line-by-line: o2/o1/o2p/op/n4s/n2d/no/ne/xnmbar/
// xnmbari read time_level (Fortran passes itp, the previous step's value,
// **not** itc just written by elden/oplus); n2 and n2p/nplus/nop/xiop2p/xiop2d
// are time-independent 3D fields.
//
// Temperature-dependent rk1/rk2/rk3/ra1/ra2/ra3/rk19/rk20/rk25 are read from
// work (produced by chemrates_tdep); remaining rk* are named constants in
// chemrates.h. Loops over lon0:lon1 only, with no MPI.
void IonChemistryHeating(const DerivedConstants& constants, const State& input,
                         int time_level, int lev0, int lev1, int lon0, int lon1,
                         int lat, ThermalWorkspace* work);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_QJION_H_
