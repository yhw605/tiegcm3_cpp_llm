#ifndef TIEGCM_COMPOSITION_NEWTON_H_
#define TIEGCM_COMPOSITION_NEWTON_H_

#include "constants.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

void NewtonCooling(const DerivedConstants& constants, const Grid& grid,
                   const State& state, int time_level, int year, int day,
                   double seconds, int lev0, int lev1, int lon0, int lon1,
                   int lat, ThermalWorkspace* work);

void NewtonAtomicOxygen(const DerivedConstants& constants, const Grid& grid,
                        const State& state, int time_level, int lev0, int lev1,
                        int lon0, int lon1, int lat, ThermalWorkspace* work);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_NEWTON_H_
