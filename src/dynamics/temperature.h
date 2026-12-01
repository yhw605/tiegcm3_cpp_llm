#ifndef TIEGCM_DYNAMICS_TEMPERATURE_H_
#define TIEGCM_DYNAMICS_TEMPERATURE_H_

#include "constants.h"
#include "filter.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// dt.F. Reads qtotal and qji_tn from work. Vertical velocity uses the output_level
// slice of omega (dynamics.F:874 passes w(...,itc) just written by swdot in this step).
// Writes updated TN and TN_NM to itc. After each latitude, saves tlbc into tlbc_nm
// and writes this step's t_lbc into tlbc. Returns the max relative tridiagonal residual.
//
// When tn_filter is non-empty, invokes filter_tn on the newly solved tn between the
// second and third latitude sweeps (dt.F:389, levels lev0..lev1, same code path as
// filter_uv); an empty callback disables filtering. Matching Fortran: lev1 still holds
// spval from the previous step, ring filtering operates independently per level without
// contaminating lev1-1, and the third sweep resets lev1 back to kMissing.
// day is day-of-year 1..366 (Fortran iday): when eddy_dif>0, eddy diffusion background
// is looked up by day.
double AdvanceTemperature(const DerivedConstants& constants, const State& input,
                          int time_level, int output_level, int lev0, int lev1,
                          int lon0, int lon1, int lat0, int lat1, int lon_max,
                          int day, ThermalWorkspace* work, State* state,
                          const GlobalRingFilter& tn_filter = {});

// At the end of updating this latitude in dt.F: tlbc_nm = tlbc, tlbc = t_lbc.
void StoreTemperatureBoundary(int lon0, int lon1, int lat,
                              ThermalWorkspace* work);

}  // namespace tiegcm

#endif  // TIEGCM_DYNAMICS_TEMPERATURE_H_
