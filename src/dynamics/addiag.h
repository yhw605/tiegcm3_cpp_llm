#ifndef TIEGCM_DYNAMICS_ADDIAG_H_
#define TIEGCM_DYNAMICS_ADDIAG_H_

#include "constants.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// addiag.F: derive N2, mean molecular weight, number density, scale height, and geopotential from composition.
// Bottom-level geopotential z(1) takes work->z_lbc. When tides are not written, z_lbc is background zbound.
void AddDiagnostics(const DerivedConstants& constants, const Grid& grid,
                    int time_level, int lon0, int lon1, int lat0, int lat1,
                    State* state, ThermalWorkspace* work);

}  // namespace tiegcm

#endif  // TIEGCM_DYNAMICS_ADDIAG_H_
