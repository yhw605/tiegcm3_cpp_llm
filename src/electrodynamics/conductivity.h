#ifndef TIEGCM_ELECTRODYNAMICS_CONDUCTIVITY_H_
#define TIEGCM_ELECTRODYNAMICS_CONDUCTIVITY_H_

#include <vector>

namespace tiegcm {

// Pure-kernel inputs for lamdas.F (single latitude band). 2D quantities are stored
// flat in (k,i) order with k=0..nlev-1 (full levels), i=0..nlon-1, index k*nlon+i;
// conductivities, collision frequencies, and heating are only meaningful on half
// levels k=0..nlev-2. Magnetic quantities are stored per column i.
struct ConductivityInput {
  int nlev = 0;  // full levels = lev1-lev0+1
  int nlon = 0;
  // Neutral/ion/electron temperatures, composition (mass mixing ratios), number densities (1/cm3)
  std::vector<double> tn, xnmbar, o2, o1, he, n2, ti, te;
  std::vector<double> o2p, op, nplus, n2p, nop;
  std::vector<double> Etot;  // Total electric field (matches ionvel output)
  // Magnetic quantities (per column), from MagFieldDerived
  std::vector<double> bmod2, dipmag, csdec, sndec, sn2dec, rlatm;
  double colfac = 1.5;  // O+-O resonant collision factor (input default 1.5)
  double dipmin = 0.0;  // Minimum magnetic dip threshold = sin(2*dlat*dtr)
};

struct ConductivityResult {
  int nlev = 0, nlon = 0;
  std::vector<double> lxx, lyy, lxy, lyx;  // Geographic ion drag [1/s] (full levels)
  std::vector<double> lamda1;              // Magnetic eastward ion drag [1/s] (full levels)
  std::vector<double> lamda2;              // Magnetic Hall drag [1/s] (full levels)
  std::vector<double> ped, hall;           // Pedersen/Hall conductivities [S/m] (half levels k<nlev-1)
  std::vector<double> Q1, Q2;              // Electron ohmic / electrojet turbulent heating (half levels)

  std::size_t Idx(int k, int i) const {
    return static_cast<std::size_t>(k) * nlon + i;
  }
};

// Compute ion drag coefficients, Pedersen/Hall conductivities, and electrojet heating (faithful port of lamdas.F).
[[nodiscard]] ConductivityResult LamdasColumn(const ConductivityInput& in);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_CONDUCTIVITY_H_
