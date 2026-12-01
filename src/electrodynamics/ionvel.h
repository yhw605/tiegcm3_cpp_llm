#ifndef TIEGCM_ELECTRODYNAMICS_IONVEL_H_
#define TIEGCM_ELECTRODYNAMICS_IONVEL_H_

#include <cstddef>
#include <vector>

namespace tiegcm {

// Pure kernel input for ionvel.F (single latitude band). ex/ey/ez are electric
// field components on the magnetic grid, z is geopotential height (cm), and 2D
// fields are stored flat as (k,i) = k*nlon+i.
// rjac*/xb/yb/zb/bmod are per-column magnetic geometry (from MagneticGeometry).
struct IonVelInput {
  int nlev = 0;  // = lev1-lev0+1
  int nlon = 0;
  std::vector<double> z;
  std::vector<double> ex, ey, ez;
  std::vector<double> rjac11, rjac21, rjac12, rjac22;  // per column
  std::vector<double> xb, yb, zb, bmod;                // per column (gauss)
  double re = 6.37122e8;                               // Earth radius (cm)
  // Clamp ui/vi to +/-2000 m/s during GAMERA coupling (MAGE modification at
  // ionvel.F:104-110; never clamped in non-GAMERA builds). Stored in m/s and
  // clamped before multiplying by 100 to convert to cm/s.
  bool gamera_clamp = false;
};

struct IonVelResult {
  int nlev = 0, nlon = 0;
  std::vector<double> ui, vi, wi;  // eastward/northward/upward ion drifts (cm/s)
  std::vector<double> Etot;        // total electric field

  std::size_t Idx(int k, int i) const {
    return static_cast<std::size_t>(k) * nlon + i;
  }
};

// Compute ExB ion drifts from electric field (faithful port of ionvel.F).
[[nodiscard]] IonVelResult IonvelColumn(const IonVelInput& in);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_IONVEL_H_
