#ifndef TIEGCM_COMPOSITION_ELDEN_H_
#define TIEGCM_COMPOSITION_ELDEN_H_

#include <cstddef>
#include <vector>

#include "constants.h"
#include "grid.h"
#include "state.h"
#include "workspace.h"

namespace tiegcm {

// Pure-kernel input for elden.F:1-244: one latitude band with nlon columns.
// 2D arrays are stored flat as (k,i) with k=0..nlev-1 (full levels) and
// i=0..nlon-1, indexed by k*nlon+i.
// Number densities are in cm^-3; mixing ratios are mass mixing ratios.
struct ElectronDensityInput {
  int nlev = 0, nlon = 0;
  std::vector<double> xnmbar, o2, o1, n2, n2d, no, n4s;
  std::vector<double> op;      // O+ at the current time level (op in elden.F:27)
  std::vector<double> op_upd;  // Updated O+; Fortran passes op(...,itc)
  std::vector<double> xiop2p, xiop2d;  // Steady-state O+(2P)/O+(2D) from oplus
  // Temperature-dependent rates and branching ratios from chemrates_tdep
  std::vector<double> rk1, rk2, rk3, beta9, ra1, ra2, ra3;
  // Photoionization rates after adding qrj and qinite
  std::vector<double> qnp, qnop, qo2p, qn2p;

  [[nodiscard]] std::size_t Idx(const int k, const int i) const {
    return static_cast<std::size_t>(k) * nlon + i;
  }
};

struct ElectronDensityResult {
  int nlev = 0, nlon = 0;
  std::vector<double> nplus, n2p, nop, o2p, electrons;
  // Quartic-equation root at each level (clamped below at 1). There is no root
  // at the top level: Fortran only loops k=lev0:lev1-1, and electrons(lev1) is
  // obtained by extrapolating the root.
  std::vector<double> root;

  [[nodiscard]] std::size_t Idx(const int k, const int i) const {
    return static_cast<std::size_t>(k) * nlon + i;
  }
};

// Solves electron density and four molecular ions for one latitude band (faithful
// port of elden.F). constants only provides the rmassinv values from cons.F.
[[nodiscard]] ElectronDensityResult EldenColumn(
    const DerivedConstants& constants, const ElectronDensityInput& in);

// Assembles EldenColumn per latitude and writes back to State: ne(...,itc),
// o2p(...,itc), and 3D nplus/n2p/nop. Reads only itp and the op written to itc
// by oplus, looping only over lon0:lon1 -- like lamdas, no halos and no MPI.
// Positioned at dynamics.F:371, after oplus and before lamdas.
void SolveElectronDensity(const DerivedConstants& constants, const Grid& grid,
                          const ThermalWorkspace& work, int lon0, int lon1,
                          int lat0, int lat1, State* state);

}  // namespace tiegcm

#endif  // TIEGCM_COMPOSITION_ELDEN_H_
