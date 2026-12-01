#ifndef TIEGCM_ELECTRODYNAMICS_ION_DRAG_H_
#define TIEGCM_ELECTRODYNAMICS_ION_DRAG_H_

#include "grid.h"
#include "magfield.h"
#include "state.h"

namespace tiegcm {

// Per-latitude orchestration of lamdas, matching dynamics.F:418-441:
//   do lat=lat0,lat1 ; call lamdas(...,1,nlevp1,lon0,lon1,lat)
// Reads tn/xnmbar/o2/o1/he/ti/te/o2p/op at input's time_level (itp in Fortran),
// as well as time-independent n2/nplus/n2p/nop/etot; writes lxx/lyy/lxy/lyx/lam1
// (full levels 1..nlevp1) and ped/hall/q1/q2 (half-levels 1..nlevp1-1) to state.
// When E=0 the electric field is 0 and q1/q2 remain 0; settei reads them when et is true.
//
// lon0..lon1 and lat0..lat1 are this task's interior model indices (lon0:lon1 and
// lat0:lat1 in Fortran mpi.F, including periodic points assigned to end tasks).
// lamdas loops only over this range and neither reads nor writes the ±2 halos,
// so no MPI communication occurs here.
//
// Magnetic quantities are taken from DeriveMagField's interior grid using magdyn's
// periodic extension along model longitude: Fortran stores rlatm/dipmag/sndec/...
// at model longitude i+2 (magfield.F:122-131) and writes periodic points as copies
// of the last/first two interior columns (magfield.F:160-178).
//
// colfac is namelist COLFAC (input.F:618-620, default 1.5); lamdas.F:163 and
// oplus.F:371 share the same key, so the caller passes it in once from Input and
// neither consumer keeps its own default.
void ComputeIonDrag(const Grid& grid, const State& input, int time_level,
                    int lon0, int lon1, int lat0, int lat1,
                    const MagFieldDerived& magnetic, double colfac,
                    State* state);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_ION_DRAG_H_
