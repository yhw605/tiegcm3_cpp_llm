#ifndef TIEGCM_DYNAMICS_HDIF_H_
#define TIEGCM_DYNAMICS_HDIF_H_

#include "constants.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// Three steps from hdif.F. Fortran exchanges fkmh after hdif1 (hdif.F:101-102)
// and exchanges the six kld* arrays after hdif2 (hdif_bndlatlons,
// hdif.F:294-330); both are handled by the caller so the kernels never touch MPI.
// The exchanges between the three steps cannot be omitted: hdif2 reads fkmh
// up to lat1+2 and hdif3 reads kld* out to lon0-2 and lon1+2, which lie in
// halo cells that the local task cannot compute.
//
// In single-process runs both exchanges are no-ops (see ExchangeHalo3d), so
// these three steps are bit-identical to Fortran's single-process fallback path.

// hdif1: compute fnrh and fkmh from neutral winds and mbar/tn_nm.
void DiffusionCoefficients(const DerivedConstants& constants,
                           const State& state, int time_level, int lev0,
                           int lev1, int lon0, int lon1, int lat0, int lat1,
                           ThermalWorkspace* work);

// hdif2: compute the six horizontal diffusion coefficients kld* from fkmh/fnrh
// and halo values of wind, temperature, and composition.
void DiffusionTerms(const DerivedConstants& constants, const State& state,
                    int time_level, int lev0, int lev1, int lon0, int lon1,
                    int lat0, int lat1, ThermalWorkspace* work);

// hdif3: compute diffusion fluxes hd* from kld*, fnrh, and cp.
void DiffusionFluxes(const DerivedConstants& constants, int lev0, int lev1,
                     int lon0, int lon1, int lat0, int lat1,
                     ThermalWorkspace* work);

}  // namespace tiegcm

#endif  // TIEGCM_DYNAMICS_HDIF_H_
