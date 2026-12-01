#ifndef TIEGCM_COMPOSITION_CHAPMAN_H_
#define TIEGCM_COMPOSITION_CHAPMAN_H_

#include "constants.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// chapman.F: vertical column density and slant column. Z uses itc; temperature
// and composition use time_level.
void Chapman(const DerivedConstants& constants, const Grid& grid,
             const State& state, int time_level, int day, double seconds,
             int lev0, int lev1, int lon0, int lon1, int lat,
             ThermalWorkspace* work);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_CHAPMAN_H_
