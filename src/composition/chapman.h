#ifndef TIEGCM_COMPOSITION_CHAPMAN_H_
#define TIEGCM_COMPOSITION_CHAPMAN_H_

#include "constants.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// chapman.F：垂直柱密度和斜柱。Z 用 itc，温度和成分用 time_level。
void Chapman(const DerivedConstants& constants, const Grid& grid,
             const State& state, int time_level, int day, double seconds,
             int lev0, int lev1, int lon0, int lon1, int lat,
             ThermalWorkspace* work);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_CHAPMAN_H_
