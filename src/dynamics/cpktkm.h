#ifndef TIEGCM_DYNAMICS_CPKTKM_H_
#define TIEGCM_DYNAMICS_CPKTKM_H_

#include "constants.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// cpktkm.F: specific heat, molecular thermal conductivity, and molecular viscosity.
void SpecificHeat(const DerivedConstants& constants, const State& state,
                  int time_level, int lev0, int lev1, int lon0, int lon1,
                  int lat, ThermalWorkspace* work);

}  // namespace tiegcm

#endif  // TIEGCM_DYNAMICS_CPKTKM_H_
