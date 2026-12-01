#ifndef TIEGCM_ELECTRODYNAMICS_HEELIS_H_
#define TIEGCM_ELECTRODYNAMICS_HEELIS_H_

#include <array>
#include <span>

namespace tiegcm {

// Parameters dedicated to heelis from aurora_cons in aurora.F.
// Index 0 = southern hemisphere (Fortran isouth=1), 1 = northern hemisphere (inorth=2).
// All values are in radians or volts.
// These depend only on ctpoten and byimf, independent of hemispheric power: power only
// enters the auroral oval (e1/e2/h1/h2/rrad), which will be ported with auroral heating.
struct HeelisParams {
  std::array<double, 2> theta0;   // Convection reversal boundary (rad)
  std::array<double, 2> offc;     // Convection offset toward 0 MLT from magnetic pole (rad)
  std::array<double, 2> dskofc;   // Convection offset toward 18 MLT, By-dependent (rad)
  std::array<double, 2> phid;     // Dayside convection throat longitude (rad)
  std::array<double, 2> phin;     // Nightside convection throat longitude (rad)
  std::array<double, 2> psim;     // Maximum morning-cell potential (V)
  std::array<double, 2> psie;     // Minimum evening-cell potential (V)
  std::array<double, 2> pcen;     // Potential at convection center (V)
  std::array<double, 2> phidp0;   // Dayside throat positive-side curvature (rad)
  std::array<double, 2> phidm0;   // Dayside throat negative-side curvature (rad)
  std::array<double, 2> phinp0;   // Nightside throat positive-side curvature (rad)
  std::array<double, 2> phinm0;   // Nightside throat negative-side curvature (rad)
  std::array<double, 2> rr1;      // Exponential falloff of convection with radius
};

// Heelis-related part of the non-AMIE branch in aurora_cons.
// ctpoten in kV, byimf in nT. When heelis is true, byloc is clamped to [-11, 7],
// matching potential_model == 'HEELIS'.
[[nodiscard]] HeelisParams AuroraConsHeelis(double ctpoten, double byimf,
                                            bool heelis);

// potm + flwv32 from heelis.F.
// ylatm(nmlat) and ylonm(nmlon+1) are magnetic grid lat/lon (rad); sunlon is solar
// magnetic longitude (rad). phihm is a column-major (nmlon+1)*nmlat output in V,
// with element (i,j) at (j-1)*(nmlon+1)+(i-1). Zero for |ylatm| <= pi/6; last col = first col (longitude periodic).
void HeelisPotential(const HeelisParams& params, std::span<const double> ylatm,
                     std::span<const double> ylonm, double sunlon,
                     std::span<double> phihm);

}  // namespace tiegcm

#endif  // TIEGCM_ELECTRODYNAMICS_HEELIS_H_
