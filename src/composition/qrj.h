#ifndef TIEGCM_COMPOSITION_QRJ_H_
#define TIEGCM_COMPOSITION_QRJ_H_

#include "constants.h"
#include "solar_spectrum.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// qrj.F. Slant columns and beta9 must already be populated in work. Heating is added
// to qtotal, and ionization rates are left in place.
// When eclipse_factor is non-null, multiplies EUV sum1 and SRC sigchap by index i
// (qrj.F:257, 392). Null pointer corresponds to doEclipse=.false. without multiplication.
void SolarHeating(const DerivedConstants& constants,
                  const SolarSpectrum& spectrum, const State& state,
                  int time_level, int lev0, int lev1, int lon0, int lon1,
                  int lat, double f107, double sfeps, ThermalWorkspace* work,
                  const double* eclipse_factor = nullptr);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_QRJ_H_
