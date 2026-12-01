#ifndef TIEGCM_COMPOSITION_SETTEI_H_
#define TIEGCM_COMPOSITION_SETTEI_H_

#include "constants.h"
#include "oplus.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// Namelist scalars used by settei (defaults from input.F). When et is true,
// reads State's q1/q2 (half-level heating just written by lamdas), matching
// settei.F:445 and 539-541.
struct ElectronTemperatureConfig {
  double f107 = 0;
  // 4=Swartz & Nisbet (1972) 4th-order, 6=Smithtro & Solomon (2008) 6th-order.
  // input.F:684 default is 6, and only 4 or 6 is allowed.
  int electron_heating = 6;
  double te_cap = 10000.0;
  double ti_cap = 10000.0;
  bool et = false;
};

// settei.F: solves electron temperature (implicit tridiagonal) and ion temperature
// (algebraic). Matches the per-latitude call in dynamics.F:715, ordered after
// qjoule_ti (692) and before newton (750).
//
// Time levels match Fortran line by line: tn/o2/o1/he/ne/te/ti/op/o2p/xnmbar/
// xnmbari/scht/schti read time_level (Fortran passes itp); n2 and nplus/n2p/nop
// are time-independent 3D fields; qji_ti comes from work (just written by
// qjoule_ti). Outputs are written to te/ti in state at output_level (itc),
// with spval written at the top level lev1.
//
// It also **accumulates** electron-neutral and electron-ion collisional heating
// q_eni into work->qtotal (settei.F:632-643), so it must precede dt—dt consumes
// qtotal after qrj + qinite + qjion + settei have finished accumulating into it.
//
// The tridiagonal solve uses numerics::SolveTridiagonal (=trsolv), skipping the
// first two columns when lon0==1 and the last two columns when reaching lon_max
// (periodic columns), matching dt. Periodic columns retain their incoming old
// itc values of te before undergoing (2/7) and clamping—this is Fortran's exact
// behavior (trsolv does not write them).
// Loops only over lon0:lon1, lat0:lat1 without touching halo cells or MPI.
// Magnetic latitude rlatm and dip angle dipmag are taken from the full-grid
// SampleOplusMagnetic result.
void SolveElectronTemperature(const DerivedConstants& constants,
                              const State& input, int time_level,
                              int output_level, const OplusMagnetic& magnetic,
                              const ElectronTemperatureConfig& config, int lev0,
                              int lev1, int lon0, int lon1, int lat0, int lat1,
                              int lon_max, ThermalWorkspace* work,
                              State* state);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_SETTEI_H_
