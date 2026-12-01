#ifndef TIEGCM_ELECTRODYNAMICS_MAG_GRID_H_
#define TIEGCM_ELECTRODYNAMICS_MAG_GRID_H_

#include <vector>

#include "grid.h"

namespace tiegcm {

// Dynamo magnetic grid (consdyn in cons.F), in radians.
// ylatm is non-uniform: uniform in auxiliary angle theta0, mapped to magnetic
//   latitude via r0/r1/alfa (compressed near equator, stretched toward poles).
//   ylatm(1) = -π/2 and ylatm(nmlat) = +π/2 retain exact pole values.
// ylonm is uniform: -π + (i-1)*dlonm for i=1..nmlon+1, endpoint = +π (periodic).
struct MagneticGrid {
  int nmlat = 0;               // 3*2^nres + 1
  int nmlon = 0;               // 5*2^(nres-1)
  std::vector<double> ylatm;   // nmlat
  std::vector<double> ylonm;   // nmlon + 1
  std::vector<double> rcos0s;  // nmlat: sqrt((1+tanths²)/(1+tanth0²)), pole = 1
  // table(:,2) from consdyn (cons.F:488-515): 91 entries, indices 0..90 map to
  // Fortran 1..91. table(i,1) = (i-1)*dtheta (θ0, dtheta = π/180); table(i,2)
  // is θ0 solved by 7 Newton iterations so the forward ylatm map (θ0 -> λs)
  // gives (i-1)°. Vertical field-line interpolation in pthreed uses it to
  // invert footpoint magnetic latitude λ back to θ0 and locate the ylatm row.
  std::vector<double> table2;  // 91

  [[nodiscard]] static MagneticGrid FromGrid(const Grid& grid);
};

// History-file coordinates mlon/mlat/mlev/imlev. Lon/lat come from
// gmlon = ylonm*rtd and gmlat = ylatm*rtd in cons.F; levels start at
// zpbot_dyn = -8.25 and zpibot_dyn = -8.5 with the same step as geographic dlev.
struct MagneticHistoryAxes {
  std::vector<double> mlon;
  std::vector<double> mlat;
  std::vector<double> mlev;
  std::vector<double> imlev;

  [[nodiscard]] static MagneticHistoryAxes FromGrid(const Grid& grid);
};

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_MAG_GRID_H_
